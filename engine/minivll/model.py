"""实验 05 · 完整前向：组装手写版 Qwen3ForCausalLM 并跑出第一句话。

本模块把前四个实验的产出装配成完整模型（⛓️ 第一阶段集成点）：

    实验01 weights   → load_weights()：读分片、按映射表改名、tied 冗余丢弃
    实验03 layers    → RMSNorm / RoPE / SwiGLU
    实验04 attention → GQA 注意力（含 KV 拼接接口）
    实验02 tokenizer → generate() 的 chat 模板与编解码

结构（与 HF Qwen3ForCausalLM 同构）：

    tokens → embed_tokens → [input_norm → attn → ⊕] × N → [post_norm → mlp → ⊕] → norm → lm_head
                            └──────── 每层一个 DecoderLayer，residual 流贯穿 ────────┘

tied embedding：lm_head 权重直接复用 embed_tokens（实验 01 对账的两种存法在此收敛）。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import safe_open

from .attention import Attention
from .cache import KVCache
from .layers import RMSNorm, RoPE, SwiGLU
from .weights import to_minivll_name


def load_weights(model_dir: str | Path, dtype: torch.dtype = torch.float32,
                 device: str = "cpu") -> dict[str, torch.Tensor]:
    """读全部 safetensors 分片，HF 名 → minivll 名。

    tied 冗余的 lm_head.weight 丢弃（embed_tokens 为准，实验 01 对账结论）；
    映射表外的名字直接报错——对账阶段该拦的这里绝不放行。
    """
    out: dict[str, torch.Tensor] = {}
    for sp in sorted(Path(model_dir).glob("*.safetensors")):
        with safe_open(sp, framework="pt", device="cpu") as f:
            for name in f.keys():
                if name == "lm_head.weight":        # tied 冗余（0.6B 独有，见实验 01）
                    continue
                mapped = to_minivll_name(name)
                if mapped is None:
                    raise ValueError(f"映射表外的权重名：{name}")
                out[mapped] = f.get_tensor(name).to(dtype).to(device)
    return out


class DecoderLayer:
    """一个解码层：input_norm → attention → ⊕ → post_norm → mlp → ⊕。"""

    def __init__(self, w: dict[str, torch.Tensor], idx: int, cfg: dict, rope: RoPE) -> None:
        eps = cfg.get("rms_norm_eps", 1e-6)
        p = f"layers.{idx}."
        self.input_norm = RMSNorm(w[p + "input_norm.weight"], eps)
        self.post_norm = RMSNorm(w[p + "post_norm.weight"], eps)
        self.attn = Attention(
            w[p + "attn.q_proj.weight"], w[p + "attn.k_proj.weight"],
            w[p + "attn.v_proj.weight"], w[p + "attn.o_proj.weight"],
            w[p + "attn.q_norm.weight"], w[p + "attn.k_norm.weight"],
            cfg["num_attention_heads"], cfg["num_key_value_heads"], rope, eps)
        self.mlp = SwiGLU(w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"],
                          w[p + "mlp.down_proj.weight"])

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor,
                k_past: torch.Tensor | None = None,
                v_past: torch.Tensor | None = None):
        """返回 (新隐状态, 本层全量 K, 本层全量 V)——K/V 交给上层当缓存。"""
        a, k_total, v_total = self.attn(self.input_norm(x), position_ids, k_past, v_past)
        x = x + a
        x = x + self.mlp(self.post_norm(x))
        return x, k_total, v_total

    __call__ = forward


class Model:
    """手写版 Qwen3ForCausalLM 的解码主体（embedding → N 层 → norm → tied head）。"""

    def __init__(self, w: dict[str, torch.Tensor], cfg: dict) -> None:
        self.cfg = cfg
        self.embed = w["embed_tokens.weight"]
        self.rope = RoPE(cfg["head_dim"], theta=cfg.get("rope_theta", 1_000_000.0))
        self.layers = [DecoderLayer(w, i, cfg, self.rope)
                       for i in range(cfg["num_hidden_layers"])]
        self.final_norm = RMSNorm(w["norm.weight"], cfg.get("rms_norm_eps", 1e-6))

    @torch.no_grad()
    def forward(self, tokens: list[int] | torch.Tensor,
                cache: KVCache | None = None):
        """tokens 为新进入的 token 序列（prefill 传整段，decode 传单步）。

        cache 为 KVCache（实验 07）时增量追加并复用；为 None 时无缓存前向
        （实验 05 行为）。返回 (logits [1, seq, vocab], cache)。
        """
        if not torch.is_tensor(tokens):
            tokens = torch.tensor(tokens, dtype=torch.long)
        tokens = tokens[None] if tokens.dim() == 1 else tokens
        past = cache.seq_len if cache is not None else 0
        pos = torch.arange(past, past + tokens.shape[1], device=self.embed.device)
        x = self.embed[tokens]                            # [1, seq, hidden]
        for i, layer in enumerate(self.layers):
            kp, vp = cache.get(i) if cache is not None else (None, None)
            x, k, v = layer(x, pos, kp, vp)
            if cache is not None:
                cache.update(i, k, v)
        logits = F.linear(self.final_norm(x), self.embed)  # tied lm_head
        return logits, cache


def _chat_text(messages: list[dict], enable_thinking: bool) -> str:
    """懒导入 chat 模板直写版（避免包级循环依赖）。

    add_generation_prompt 必须为 True：少了 `<|im_start|>assistant\\n`，
    模型会自己「开新一轮」——首 token 变成 <|im_start|>，回复全是思考腔。
    """
    from .tokenizer import QwenTokenizer
    return QwenTokenizer.build_chat_text(messages, add_generation_prompt=True,
                                         enable_thinking=enable_thinking)


@torch.no_grad()
def generate(model: Model, tokenizer, prompt: str | None = None,
             messages: list[dict] | None = None, max_new_tokens: int = 100,
             enable_thinking: bool = False, min_new_tokens: int = 0,
             sampler=None) -> list[int]:
    """解码循环：prefill 整段 → 逐 token decode，遇到停止符停。

    sampler=None 为贪心（argmax，实验 05 的行为）；传 Sampler（实验 06）则按
    采样链抽签。min_new_tokens > 0 时在该长度前禁用停止符（HF 同款机制）。
    """
    if messages is None:
        messages = [{"role": "user", "content": prompt or "你好"}]
    tokens = tokenizer.encode(_chat_text(messages, enable_thinking))
    cache = KVCache(len(model.layers))
    logits, cache = model.forward(tokens, cache)
    stops = {tokenizer.im_end_id, 151643}
    if sampler is not None:
        sampler.observe(tokens)
    out: list[int] = []
    row = logits[0, -1]
    for _ in range(max_new_tokens):
        if len(out) < min_new_tokens:
            # min_new_tokens 的 HF 同款机制：禁用停止符再 argmax（而不是取了再无视）
            row = row.clone()
            for s in stops:
                row[s] = -torch.inf
        nxt = sampler.step(row) if sampler is not None else int(row.argmax())
        if nxt in stops:
            break
        out.append(nxt)
        if sampler is not None:
            sampler.observe([nxt])
        logits, cache = model.forward([nxt], cache)
        row = logits[0, -1]
    return out


def load_model(model_dir: str | Path, dtype: torch.dtype = torch.bfloat16,
               device: str | None = None) -> tuple[Model, dict]:
    """一条命令拿到可用模型：读 config → 载权重 → 组装（device 缺省自动 MPS）。"""
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    w = load_weights(model_dir, dtype=dtype, device=device)
    return Model(w, cfg), cfg

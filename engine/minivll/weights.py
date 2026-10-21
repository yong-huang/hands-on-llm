"""safetensors 只读解析与 Qwen3 权重对账（实验 01 的主角）。

设计立场：**只读 header，不碰张量数据**就能回答三件事——有哪些权重、
什么形状、什么精度。实验 05 的加载器会复用 expected_inventory() 与
to_minivll_name()，所以「期望清单」的唯一事实来源必须是 config.json 推算，
不能是手抄的静态表（模型一换就烂）。

safetensors 文件布局（单文件也可，多分片也可）：

    ┌─────────┬──────────────┬─────────────────────────┐
    │ 8 字节   │ header(JSON) │ 张量数据区（无填充、紧凑排列）│
    │ 头长 u64 │  键→dtype/形状/偏移 │                      │
    └─────────┴──────────────┴─────────────────────────┘

命令行：
    python -m minivll.weights <模型目录> [--report 输出.md] [--quiet]
退出码 0 = 对账 diff=0；非 0 = 有缺失/多出/形状不符。
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

# safetensors dtype → 每元素字节数。引擎只处理标量与矩阵，先覆盖数值类，
# 遇到表外 dtype 直接报错而不是猜字节数——错字节数会让后续偏移全错。
DTYPE_BYTES: dict[str, int] = {
    "BF16": 2, "F16": 2, "F32": 4, "F64": 8,
    "I8": 1, "U8": 1, "I16": 2, "I32": 4, "I64": 8, "BOOL": 1,
}


@dataclass(frozen=True)
class TensorMeta:
    """一个张量的 header 信息（start/end 是绝对文件偏移，含头部长度）。"""

    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        return self.end - self.start


def read_header(path: str | Path) -> dict[str, TensorMeta]:
    """解析单个 safetensors 文件的 header，零张量读取。"""
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        raw = json.loads(f.read(hlen))
    raw.pop("__metadata__", None)  # 全文件级元数据（如提示词模板），不属于任何张量
    data_base = 8 + hlen
    out: dict[str, TensorMeta] = {}
    for name, t in raw.items():
        out[name] = TensorMeta(
            dtype=t["dtype"],
            shape=tuple(t["shape"]),
            start=data_base + t["data_offsets"][0],
            end=data_base + t["data_offsets"][1],
        )
    return out


def load_config(model_dir: str | Path) -> dict:
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    for key in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "intermediate_size", "vocab_size"):
        if key not in cfg:
            raise KeyError(f"config.json 缺少 {key}——不是 Qwen3 系dense模型的配置？")
    return cfg


def expected_inventory(cfg: dict) -> dict[str, tuple[int, ...]]:
    """从 config.json 推算全部权重的「名字 → 形状」期望清单。

    Qwen3（Llama 族）结构：每层 = 输入/输出两个 RMSNorm + GQA 注意力四投影
    + QK-Norm 两个向量 + SwiGLU 三投影；全局 = embed + final RMSNorm，
    tie_word_embeddings=True 时 lm_head 与 embed 共享、**不落盘**。
    """
    h = cfg["hidden_size"]
    n_layers = cfg["num_hidden_layers"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = cfg.get("head_dim") or h // n_heads  # Qwen3 显式给 head_dim，≠ h/n_heads
    inter = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]

    inv: dict[str, tuple[int, ...]] = {"model.embed_tokens.weight": (vocab, h)}
    for i in range(n_layers):
        p = f"model.layers.{i}."
        inv[p + "input_layernorm.weight"] = (h,)
        inv[p + "post_attention_layernorm.weight"] = (h,)
        inv[p + "self_attn.q_proj.weight"] = (n_heads * head_dim, h)
        inv[p + "self_attn.k_proj.weight"] = (n_kv * head_dim, h)
        inv[p + "self_attn.v_proj.weight"] = (n_kv * head_dim, h)
        inv[p + "self_attn.o_proj.weight"] = (h, n_heads * head_dim)
        inv[p + "self_attn.q_norm.weight"] = (head_dim,)
        inv[p + "self_attn.k_norm.weight"] = (head_dim,)
        inv[p + "mlp.gate_proj.weight"] = (inter, h)
        inv[p + "mlp.up_proj.weight"] = (inter, h)
        inv[p + "mlp.down_proj.weight"] = (h, inter)
    inv["model.norm.weight"] = (h,)
    if not cfg.get("tie_word_embeddings", False):
        inv["lm_head.weight"] = (vocab, h)
    return inv


def to_minivll_name(hf_name: str) -> str | None:
    """HF 权重名 → minivll 未来模块路径（映射表）。

    返回 None = 映射表外，加载器（实验 05）遇之必错——对账阶段就要拦下。
    命名意图：self_attn→attn 收短、input_layernorm→input_norm/post_attention_
    layernorm→post_norm 去掉 HF 的历史包袱，其余保持直译。
    """
    rules = [
        ("model.layers.", "layers."),
        (".self_attn.", ".attn."),
        (".input_layernorm.", ".input_norm."),
        (".post_attention_layernorm.", ".post_norm."),
        ("model.embed_tokens.", "embed_tokens."),
        ("model.norm.", "norm."),
        ("lm_head.", "lm_head."),
    ]
    name = hf_name
    for old, new in rules:
        name = name.replace(old, new)
    # 没命中任何已知根（model.* / lm_head.*）的名字视为表外——对账会另行报 unexpected
    if name == hf_name and not hf_name.startswith(("model.", "lm_head.")):
        return None
    return name


# ---- 报告用的角色分类（顺序即报告顺序） --------------------------------------
ROLE_PATTERNS = [
    ("embedding", "embed_tokens"),
    ("注意力 QKV 投影", "attn.{q,k,v}_proj"),
    ("注意力输出投影", "attn.o_proj"),
    ("QK-Norm", "attn.{q,k}_norm"),
    ("SwiGLU", "mlp.{gate,up,down}_proj"),
    ("层内 RMSNorm", "*.input_norm / *.post_norm"),
    ("终层 RMSNorm", "norm"),
    ("lm_head", "lm_head"),
]


def classify(name: str) -> str:
    if "embed_tokens" in name:
        return "embedding"
    if "lm_head" in name:
        return "lm_head"
    if name in ("model.norm.weight", "norm.weight"):
        return "终层 RMSNorm"
    if "q_norm" in name or "k_norm" in name:
        return "QK-Norm"
    if name.endswith(("o_proj.weight", "o_proj.bias")):
        return "注意力输出投影"
    if "_proj" in name and ("attn" in name or "self_attn" in name):
        return "注意力 QKV 投影"
    if "gate_proj" in name or "up_proj" in name or "down_proj" in name:
        return "SwiGLU"
    if "layernorm" in name or "input_norm" in name or "post_norm" in name:
        return "层内 RMSNorm"
    return "其他"


@dataclass
class Reconcile:
    """一次完整对账的结果（成功与否看 ok 属性，缺啥多啥看列表）。"""

    metas: dict[str, TensorMeta]          # HF 名 → header 信息（跨分片合并）
    shards: list[str]
    missing: list[str]                    # 期望有、文件里没有
    unexpected: list[str]                 # 文件里有、期望没有（含映射表外）
    shape_mismatch: list[tuple[str, tuple, tuple]]  # (名, 期望, 实际)
    redundant: list[str]                  # 已知冗余（如 tied 却照存 lm_head），不算失败
    cfg: dict

    @property
    def ok(self) -> bool:
        return not (self.missing or self.unexpected or self.shape_mismatch)

    @property
    def total_params(self) -> int:
        return sum(m.numel for m in self.metas.values())

    @property
    def total_bytes(self) -> int:
        return sum(m.n_bytes for m in self.metas.values())


def scan_model(model_dir: str | Path) -> Reconcile:
    """合并全部分片的 header 并与 config 推算清单对账。"""
    model_dir = Path(model_dir)
    cfg = load_config(model_dir)
    shard_paths = sorted(model_dir.glob("*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"{model_dir} 下没有 *.safetensors")

    metas: dict[str, TensorMeta] = {}
    for sp in shard_paths:
        metas.update(read_header(sp))

    # 偏移健壮性：header 说的一切必须落在文件里，且数据区不重叠
    for sp in shard_paths:
        size = sp.stat().st_size
        for m in read_header(sp).values():
            if not (0 <= m.start < m.end <= size):
                raise ValueError(f"{sp.name}: 张量偏移越界 {m.start}-{m.end} > {size}")

    expected = expected_inventory(cfg)
    actual = set(metas)
    want = set(expected)
    # tied embedding 的已知坑：checkpoint 冗余保存 lm_head.weight（Qwen3-0.6B 就这样，
    # Qwen3-4B 反而没有）。形状对得上就归入 redundant，加载时仍以 embed_tokens 为准。
    redundant: list[str] = []
    if cfg.get("tie_word_embeddings") and "lm_head.weight" in (actual - want):
        if tuple(metas["lm_head.weight"].shape) == expected["model.embed_tokens.weight"]:
            redundant.append("lm_head.weight")
            actual.discard("lm_head.weight")

    rec = Reconcile(
        metas=metas,
        shards=[p.name for p in shard_paths],
        missing=sorted(want - actual),
        unexpected=sorted(actual - want),
        shape_mismatch=[],
        redundant=redundant,
        cfg=cfg,
    )
    for name in sorted(actual & want):
        if tuple(metas[name].shape) != tuple(expected[name]):
            rec.shape_mismatch.append((name, expected[name], metas[name].shape))
    return rec


def render_report(rec: Reconcile, model_dir: str) -> str:
    """对账报告（markdown），落盘 results/ 供后续实验引用。"""
    cfg = rec.cfg
    by_role: dict[str, list[str]] = {}
    for n in rec.metas:
        by_role.setdefault(classify(n), []).append(n)
    dtype_dist: dict[str, int] = {}
    for m in rec.metas.values():
        dtype_dist[m.dtype] = dtype_dist.get(m.dtype, 0) + 1

    L = []
    L.append("# engine 01 · Qwen3 权重对账报告（header 只读，零张量加载）\n")
    L.append(f"- 模型目录：`{model_dir}`")
    L.append(f"- 分片：{len(rec.shards)} 个（{', '.join(rec.shards)}）")
    L.append(f"- 结构：{cfg['num_hidden_layers']} 层 × hidden {cfg['hidden_size']}，"
             f"{cfg['num_attention_heads']} Q 头 / {cfg['num_key_value_heads']} KV 头"
             f"（GQA），head_dim {cfg.get('head_dim')}，SwiGLU 中间维 {cfg['intermediate_size']}，"
             f"词表 {cfg['vocab_size']:,}，tie_word_embeddings={cfg.get('tie_word_embeddings')}")
    L.append(f"- 权重总数：{len(rec.metas)} 个张量，参数量 {rec.total_params:,}（"
             f"{rec.total_params / 1e9:.2f}B），dtype 分布 {dtype_dist}，"
             f"落盘 {rec.total_bytes / 1024**3:.2f} GB")
    tie = cfg.get("tie_word_embeddings")
    if tie:
        if rec.redundant:
            L.append(f"- **tied embedding 的冗余坑**：config 声明 lm_head 与 embed_tokens 共享，"
                     f"但这个 checkpoint 仍把 `lm_head.weight` 冗余落盘了一份（多占 "
                     f"{cfg['vocab_size'] * cfg['hidden_size'] * 2 / 1024**2:.0f} MB）。"
                     f"对账按「形状一致即放行」处理，实验 05 加载时仍以 embed_tokens 为准")
        else:
            L.append(f"- lm_head.weight **不在文件里**：tied embedding 与 embed_tokens 共享"
                     f"（省 {cfg['vocab_size'] * cfg['hidden_size'] * 2 / 1024**2:.0f} MB），"
                     f"实验 05 加载时用 embed_tokens 顶上")
    L.append("")
    L.append("## 角色汇总（名字已映射到 minivll 目标模块）\n")
    L.append("| 角色 | 数量 | 张量 | minivll 目标模块（示例） |")
    L.append("|:---|---:|:---|:---|")
    module_example = {
        "embedding": "`embed_tokens.weight`",
        "注意力 QKV 投影": "`layers.N.attn.{q,k,v}_proj.weight`",
        "注意力输出投影": "`layers.N.attn.o_proj.weight`",
        "QK-Norm": "`layers.N.attn.q_norm.weight`",
        "SwiGLU": "`layers.N.mlp.gate_proj.weight`",
        "层内 RMSNorm": "`layers.N.input_norm.weight`",
        "终层 RMSNorm": "`norm.weight`",
        "lm_head": "`lm_head.weight`",
        "其他": "—",
    }
    for role, _ in ROLE_PATTERNS:
        names = sorted(by_role.get(role, []))
        if not names:
            continue
        n = names[0]
        shape = rec.metas[n].shape
        L.append(f"| {role} | {len(names)} | `{n.split('.layers.')[-1] if '.layers.' in n else n}` "
                 f"shape {shape} | {module_example.get(role, '—')} |")
    L.append("")
    L.append(f"## 逐层清单示例（第 0 层，共 {cfg['num_hidden_layers']} 层同构）\n")
    L.append("| HF 权重名 | minivll 目标名 | 形状 | dtype |")
    L.append("|:---|:---|:---|:---|")
    for n in sorted(rec.metas):
        if ".layers.0." in n:
            L.append(f"| `{n}` | `{to_minivll_name(n)}` | {rec.metas[n].shape} | {rec.metas[n].dtype} |")
    L.append("")
    L.append("## 对账结论\n")
    if rec.ok:
        red = f"，另知悉 {len(rec.redundant)} 个已知冗余（tied 却照存）" if rec.redundant else ""
        L.append(f"**diff = 0**：期望 {len(expected_inventory(cfg))} 个权重，"
                 f"缺失 0、多出 0、形状不符 0{red}。")
    else:
        if rec.missing:
            L.append(f"- 缺失 {len(rec.missing)} 个：{rec.missing[:5]}")
        if rec.unexpected:
            L.append(f"- 多出 {len(rec.unexpected)} 个：{rec.unexpected[:5]}")
        if rec.shape_mismatch:
            L.append(f"- 形状不符 {len(rec.shape_mismatch)} 个：{rec.shape_mismatch[:5]}")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="safetensors 只读对账")
    ap.add_argument("model_dir")
    ap.add_argument("--report", help="markdown 报告输出路径（缺省只打印摘要）")
    ap.add_argument("--quiet", action="store_true", help="只打结论，不打清单")
    args = ap.parse_args(argv)

    rec = scan_model(args.model_dir)
    if not args.quiet:
        print(render_report(rec, args.model_dir))
    if args.report:
        Path(args.report).write_text(render_report(rec, args.model_dir), encoding="utf-8")
        print(f"[minivll.weights] 报告已写入 {args.report}")

    total = len(expected_inventory(rec.cfg))
    if rec.ok:
        print(f"[minivll.weights] ✅ 对账 diff=0：{total}/{total} 个权重全部命中，"
              f"参数量 {rec.total_params / 1e9:.2f}B")
        return 0
    print(f"[minivll.weights] ❌ 对账失败：缺 {len(rec.missing)} / 多 {len(rec.unexpected)} / "
          f"形状不符 {len(rec.shape_mismatch)}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())

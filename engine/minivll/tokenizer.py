"""实验 02 · Tokenizer：byte-level BPE 教学实现 + Qwen 分词器薄封装。

两个角色，依赖纪律不同：

- **MiniBPE**：从零手写的 byte-level BPE（Byte Pair Encoding，字节对编码——
  从 256 个单字节起步，反复把语料里最高频的相邻 token 对合并成新 token）。
  纯 numpy，不依赖任何 ML 库。1MB 语料约 256 次合并，每次合并 O(n) 走 C 速度，
  纯 Python 双循环会慢百倍——这是本实验的第一个性能教训。
- **QwenTokenizer**：HF AutoTokenizer 的薄封装。15 万词表的 BPE 从零复刻没有
  教学增益（llama.cpp 同样是「转换而非重训」路线），引擎要的是**接口稳定**：
  固定 encode/decode/apply_chat 三个方法，把 transformers 的 API 变化挡在外面。
  transformers 仅在本类的 __init__ 内懒加载——import minivll.tokenizer 本身
  不需要 transformers。

chat template：build_chat_text() 是 Qwen3 ChatML 模板的 Python 直写版，
逐字符对齐 apply_chat_template（覆盖矩阵见实验 02 的验收③）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# ChatML 控制串（Qwen3 的对话框架符，非普通文本）
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


class MiniBPE:
    """byte-level BPE，教学版：训练 = 反复合并最高频相邻对；编码 = 按学习顺序重放。"""

    def __init__(self) -> None:
        self.merges: dict[int, tuple[int, int]] = {}        # 新 id -> (左 id, 右 id)
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.train_tokens = 0                               # 训练结束时的总 token 数

    # ---- 训练 --------------------------------------------------------------
    def train(self, text: str, vocab_size: int = 512) -> None:
        """从 utf-8 字节流学出 vocab_size-256 条合并规则。"""
        data = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int32)
        for step in range(vocab_size - 256):
            if data.size < 2:
                break
            pair = self._top_pair(data)
            if pair is None:                                # 最高频对只出现 1 次：再合并无意义
                break
            new_id = 256 + step
            self.merges[new_id] = pair
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            data = self._merge_array(data, pair, new_id)
        self.train_tokens = int(data.size)

    @staticmethod
    def _top_pair(data: np.ndarray) -> tuple[int, int] | None:
        """数相邻对频次（bincount 走 C），返回最高频对。"""
        base = int(data.max()) + 1
        codes = data[:-1].astype(np.int64) * base + data[1:]
        counts = np.bincount(codes)
        top = int(counts.argmax())
        if counts[top] < 2:
            return None
        return divmod(top, base)

    @staticmethod
    def _merge_array(data: np.ndarray, pair: tuple[int, int], new_id: int) -> np.ndarray:
        """把序列里所有不重叠的 pair 换成 new_id（aaa 型重叠从左向右贪心）。"""
        a, b = pair
        idx = np.flatnonzero((data[:-1] == a) & (data[1:] == b))
        if idx.size == 0:
            return data
        keep = np.ones(idx.size, dtype=bool)
        keep[1:] = np.diff(idx) > 1                         # 相邻命中 = 共享中间元素，只留前者
        out = data.copy()
        out[idx[keep]] = new_id
        return np.delete(out, idx[keep] + 1)

    # ---- 编解码 ------------------------------------------------------------
    def encode(self, text: str) -> list[int]:
        """重放合并表（学习顺序即优先级）：与训练同引擎，保证可复现。"""
        data = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int32)
        for new_id in sorted(self.merges):
            data = self._merge_array(data, self.merges[new_id], new_id)
        return data.tolist()

    def decode(self, ids) -> bytes:
        """id 序列 → 字节流。逐字节还原的前提是这些 id 出自本模型的 encode。"""
        return b"".join(self.vocab[int(i)] for i in ids)

    # ---- 持久化（observe 快速检查用） ---------------------------------------
    def save(self, path: str | Path) -> None:
        payload = {"merges": [list(self.merges[k]) for k in sorted(self.merges)],
                   "train_tokens": self.train_tokens}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.merges = {256 + i: (a, b) for i, (a, b) in enumerate(payload["merges"])}
        for new_id, (a, b) in self.merges.items():
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        self.train_tokens = payload["train_tokens"]


class QwenTokenizer:
    """Qwen3 分词器薄封装：固定引擎侧 API，隔离 transformers 接口变化。"""

    def __init__(self, model_dir: str | Path) -> None:
        from transformers import AutoTokenizer  # 懒加载：仅封装层依赖 transformers
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.im_start_id = self.tok.convert_tokens_to_ids(IM_START)
        self.im_end_id = self.tok.convert_tokens_to_ids(IM_END)

    @property
    def vocab_size(self) -> int:
        return len(self.tok)

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids))

    def apply_chat(self, messages: list[dict], add_generation_prompt: bool = False,
                   **kw) -> str:
        return self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, **kw)

    @staticmethod
    def build_chat_text(messages: list[dict], add_generation_prompt: bool = False,
                        enable_thinking: bool = True) -> str:
        """ChatML 拼串：Qwen3 chat template 的 Python 直写版。

        覆盖常规路径：system/user/assistant 三种角色 + 生成提示 + 关闭思考注入。
        模板的其余分支（工具调用、think 内嵌续写）不在引擎最小实现内。
        """
        parts = []
        for m in messages:
            parts.append(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n")
        if add_generation_prompt:
            parts.append(f"{IM_START}assistant\n")
            if enable_thinking is False:
                # Qwen3 的开关思考模式：模板在生成提示后注入空 think 块
                parts.append("<think>\n\n</think>\n\n")
        return "".join(parts)

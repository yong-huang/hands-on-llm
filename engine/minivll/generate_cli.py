"""minivll 生成 CLI：python -m minivll.generate_cli --prompt "你好"。

验收①的入口（实验 05）：手写引擎 + Qwen 分词器 + chat 模板（关闭思考）+
贪心解码，stdout 只输出模型回复文本。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from .model import generate, load_model
from .tokenizer import QwenTokenizer


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="minivll.generate_cli",
                                 description="手写推理引擎的贪心生成")
    ap.add_argument("--model", default=str(Path.home() / "models" / "Qwen3-0.6B"))
    ap.add_argument("--prompt", default="你好")
    ap.add_argument("--max-new-tokens", type=int, default=100)
    ap.add_argument("--device", default=None, help="缺省自动：MPS 可用则 mps")
    args = ap.parse_args(argv)

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = QwenTokenizer(args.model)
    model, _ = load_model(args.model, dtype=torch.bfloat16, device=device)
    ids = generate(model, tok, prompt=args.prompt,
                   max_new_tokens=args.max_new_tokens, enable_thinking=False)
    print(tok.decode(ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())

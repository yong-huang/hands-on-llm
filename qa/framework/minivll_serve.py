"""minivll_serve.py — 起 minivll 的 OpenAI 兼容服务；--quant int8 / int4 时先把权重量化再建模型。

量化走 engine/minivll/quantize.py 的导出与反量化（weight-only：权重压成 int8 / int4，计算前反量化回 bf16）。
实现方式是在进程内替换 minivll.model.load_model——api_server 在启动时才按名字导入它，替换对它生效。
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path


def _quantized_loader(quant: str):
    import torch
    from minivll import quantize as Q

    def load_model(model_dir, dtype=torch.bfloat16, device=None):
        import minivll.model as M
        device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
        weights = M.load_weights(model_dir, dtype=torch.bfloat16, device="cpu")
        path = Path(tempfile.mkdtemp(prefix="minivll-quant-")) / f"{quant}.safetensors"
        Q.export_quantized(weights, quant, str(path))
        deq = Q.load_quantized_weights(str(path), dtype)
        return M.Model({k: v.to(device) for k, v in deq.items()}, cfg), cfg
    return load_model


def main() -> None:
    ap = argparse.ArgumentParser(prog="framework.minivll_serve")
    ap.add_argument("--model", required=True)
    ap.add_argument("--quant", choices=("int8", "int4"), default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8099)
    args = ap.parse_args()
    if args.quant:
        import minivll.model as M
        M.load_model = _quantized_loader(args.quant)
    from minivll import api_server
    sys.argv = ["minivll.api_server", "--model", args.model, "--host", args.host, "--port", str(args.port)]
    api_server.main()


if __name__ == "__main__":
    main()

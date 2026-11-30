"""变异测试：往手写 kernel 里植入缺陷，验证框架抓得到。

每个变异体跑两格：
  抓捕用例  专为这个缺陷设计的输入维度 → 必须 FAIL 或 CRASH
  良性用例  常规随机输入 → 这个缺陷是绿的（说明只测随机输入抓不到它）
变异体与用例维度的对应关系写在 kernels/metal_ops.py 的 MUTANTS 里。
"""
from __future__ import annotations

import pytest

pytest.importorskip("mlx.core", reason="需要 MLX（本机 GPU）")

from kernels.metal_ops import MUTANTS

from test_ops import run_case


@pytest.mark.gpu
@pytest.mark.parametrize("mutant", sorted(MUTANTS))
def test_mutant_detected(mutant, record):
    info = MUTANTS[mutant]
    op, dtype = info["op"], "fp32"
    caught, _ = run_case(op, "metal", dtype, info["catching"], mutant=mutant)
    record(op=op, impl=f"metal+{mutant}", dtype=dtype, case=info["catching"], role="catching", **caught.as_dict())
    assert caught.verdict in ("FAIL", "CRASH"), f"变异体 {mutant} 没被 {info['catching']} 抓住：{caught.summary()}"
    if info["benign"] is None:                             # 该缺陷在常规输入下同样超差，没有良性用例
        return
    benign, _ = run_case(op, "metal", dtype, info["benign"], mutant=mutant)
    record(op=op, impl=f"metal+{mutant}", dtype=dtype, case=info["benign"], role="benign", **benign.as_dict())
    assert benign.verdict in ("EXACT", "PASS"), f"变异体 {mutant} 在良性输入 {info['benign']} 下应当是绿的：{benign.summary()}"

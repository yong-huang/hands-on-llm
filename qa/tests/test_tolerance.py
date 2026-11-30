"""容差规格自检：每个（算子, 实现, dtype）都有条目、条目带推导依据、阈值不低于实测最大值。"""
from __future__ import annotations

from pathlib import Path

import pytest

from framework.compare import DTYPES, load_tolerance

TOL = load_tolerance(Path(__file__).resolve().parents[1] / "framework" / "tolerance.yaml")
ENTRIES = TOL["overrides"]


@pytest.mark.nocard
def test_entries_carry_basis():
    """每条容差都写明怎么来的：样本数、z、实测最大值；阈值不能低于已经观测到的极值。"""
    assert len(ENTRIES) >= 6 * 3, "至少覆盖 6 个算子 × 3 种 dtype"
    ops = {k.split("/")[0] for k in ENTRIES}
    assert len(ops) >= 6 and {k.split("/")[2] for k in ENTRIES} == set(DTYPES)
    for key, e in ENTRIES.items():
        assert e["basis"].startswith("lognormal-"), key
        assert e["n"] >= 100 and e["z"] >= 2, key
        assert e["atol"] >= e["obs_max_abs"] and e["rtol"] >= e["obs_max_rel_top"], f"{key} 的阈值低于实测最大值"


@pytest.mark.gpu
def test_every_combo_has_entry():
    """项目 02 登记表里的每个组合都有细分条目，不会落到按 dtype 的兜底值上。"""
    from framework.ops import OPS
    missing = [f"{op}/{impl}/{dt}" for op, o in OPS.items() for impl in o.impls for dt in DTYPES
               if f"{op}/{impl}/{dt}" not in ENTRIES]
    assert not missing, f"缺少标定条目：{missing}"

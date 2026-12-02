"""无卡也跑的长稳判据用例：最小二乘拟合、泄漏的双条件（斜率 + R²）、平台化内存不算泄漏。"""
from __future__ import annotations

import math
import os

import pytest

from framework.soak import fd_count, leak_verdict, linreg, rss_mb

pytestmark = pytest.mark.nocard


def _samples(ys, step_s=60.0):
    return [{"t": i * step_s, "rss_mb": y} for i, y in enumerate(ys)]


def test_linreg_recovers_line_and_r2():
    slope, r2 = linreg([0, 60, 120, 180], [100, 101, 102, 103])        # 每分钟 1 MB
    assert slope == pytest.approx(1 / 60) and r2 == pytest.approx(1.0)


def test_linreg_flat_and_short_series():
    assert linreg([0, 1, 2], [5, 5, 5])[0] == pytest.approx(0.0) and linreg([0, 1, 2], [5, 5, 5])[1] == pytest.approx(1.0)
    assert all(math.isnan(v) for v in linreg([0, 1], [1, 2])) and all(math.isnan(v) for v in linreg([5, 5, 5], [1, 2, 3]))


def test_steady_growth_is_a_leak():
    v = leak_verdict(_samples([100 + i for i in range(30)]))             # 60 MB/h 的直线
    assert v["leak"] and v["slope_mb_per_h"] == pytest.approx(60.0) and v["r2"] == pytest.approx(1.0)


def test_step_then_plateau_is_not_a_leak():
    """缓存扩张后平台化：前 5 分钟涨 200 MB 然后不动。斜率是正的，但不是直线（R² 低）。"""
    v = leak_verdict(_samples([100] * 5 + [300] * 25))
    assert not v["leak"] and v["r2"] < 0.8 and "不满足泄漏的双条件" in v["reason"]


def test_slow_growth_under_limit_is_not_a_leak():
    v = leak_verdict(_samples([100 + 5 * i / 60 for i in range(60)]))  # 5 MB/h，低于 20 MB/h 的上限
    assert not v["leak"] and v["slope_mb_per_h"] == pytest.approx(5.0) and v["r2"] == pytest.approx(1.0)


def test_fewer_than_three_samples_cannot_judge():
    v = leak_verdict(_samples([1, 2]))
    assert not v["leak"] and math.isnan(v["slope_mb_per_h"]) and "样本不足" in v["reason"]


def test_rss_of_own_process_is_positive_or_unknown():
    v = rss_mb(os.getpid())
    # 自己这个 pytest 进程至少几 MB；精简容器没有 ps 时按约定记 NaN（取不到 ≠ 0 占用）
    assert v > 1.0 or (isinstance(v, float) and math.isnan(v))


def test_fd_count_never_raises():
    """lsof 不存在（精简容器）或超时都记 -1，不能把长稳实验带崩。"""
    n = fd_count(os.getpid())
    assert n == -1 or n > 2
    assert fd_count(999_999) == -1                                          # 不存在的进程

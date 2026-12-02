"""无卡也跑的比对核心用例：分级判定（EXACT / PASS / FAIL / CRASH）、atol+rtol 判据、ULP、容差表取值。只依赖 numpy。"""
from __future__ import annotations

import numpy as np
import pytest

from framework.compare import Tolerance, compare, to_np64, tol_for, ulp_distance

pytestmark = pytest.mark.nocard

TIGHT = Tolerance(atol=1e-6, rtol=1e-6)
LOOSE = Tolerance(atol=1e-2, rtol=1e-2)


def test_identical_arrays_are_exact():
    ref = np.linspace(-3, 3, 1000)
    r = compare(ref.copy(), ref, TIGHT)
    assert r.verdict == "EXACT" and r.exact and r.mismatch_ratio == 0 and r.max_abs == 0 and r.cosine == pytest.approx(1.0)


def test_small_noise_within_atol_passes():
    ref = np.ones(1000)
    got = ref + 1e-7
    r = compare(got, ref, Tolerance(atol=1e-6, rtol=0.0))
    assert r.verdict == "PASS" and not r.exact and r.mismatch_ratio == 0 and r.max_abs == pytest.approx(1e-7, abs=1e-12)


def test_error_beyond_atol_fails():
    ref = np.ones(1000)
    got = ref.copy()
    got[500] += 2e-2                       # 只坏一个元素，且超过 atol + rtol·|ref| = 0.01 + 0.01·1 = 0.02
    r = compare(got, ref, LOOSE)
    assert r.verdict == "FAIL" and r.mismatch_ratio == pytest.approx(0.001) and r.worst_index == (500,)


def test_rtol_scales_with_reference_magnitude():
    """同样的相对偏移，小量级元素靠 atol 兜住，大量级元素靠 rtol 兜住——rtol 的作用就是让容差随量级放大。"""
    ref = np.array([1.0, 1000.0, 1_000_000.0])
    got = ref * (1 + 5e-3)                                        # 0.5% 的相对误差
    assert compare(got, ref, Tolerance(atol=0.0, rtol=1e-2)).verdict == "PASS"
    assert compare(got, ref, Tolerance(atol=1.0, rtol=1e-4)).verdict == "FAIL"   # atol 只救得了第一个元素


def test_nan_where_reference_is_finite_is_crash():
    ref = np.ones(100)
    got = ref.copy()
    got[7] = np.nan
    r = compare(got, ref, LOOSE)
    assert r.verdict == "CRASH" and r.special_bad == 1 and r.worst_index == (7,) and r.nan_got == 1


def test_inf_output_is_crash_too():
    ref = np.ones(10)
    got = ref.copy()
    got[0] = np.inf
    assert compare(got, ref, LOOSE).verdict == "CRASH"


def test_nan_positions_must_match():
    ref = np.array([1.0, np.nan, 2.0])
    assert compare(ref.copy(), ref, TIGHT).verdict == "EXACT"           # NaN 位置一致：逐位相同
    r = compare(np.array([1.0, 5.0, 2.0]), ref, TIGHT)                 # 参考是 NaN、被测却吐了一个数
    assert r.verdict == "FAIL" and r.nan_ref == 1 and r.nan_got == 0
    r = compare(np.array([1.0, 2.0, np.nan]), ref, TIGHT)              # 反过来：参考有限、被测 NaN → CRASH 更严重
    assert r.verdict == "CRASH" and r.special_bad == 1


def test_allowed_ratio_tolerates_a_few_bad_elements():
    ref = np.ones(1000)
    got = ref.copy()
    got[:5] += 1.0
    assert compare(got, ref, Tolerance(atol=1e-6, rtol=0.0, allowed_ratio=0.01)).verdict == "PASS"
    got[:20] += 1.0
    assert compare(got, ref, Tolerance(atol=1e-6, rtol=0.0, allowed_ratio=0.01)).verdict == "FAIL"   # 2% > 1%


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        compare(np.ones(4), np.ones(5), TIGHT)


def test_error_metrics_on_known_perturbation():
    ref = np.array([3.0, 4.0])
    got = np.array([3.003, 4.004])                                      # 每个元素相对误差 1e-3
    r = compare(got, ref, Tolerance(atol=1e-9, rtol=0.0))
    assert r.max_rel == pytest.approx(1e-3, rel=1e-6) and r.rel_l2 == pytest.approx(1e-3, rel=1e-6)
    assert r.euc_dist == pytest.approx(np.sqrt(0.003**2 + 0.004**2)) and r.cosine == pytest.approx(1.0, abs=1e-9)
    assert r.max_abs == pytest.approx(0.004) and r.mean_abs == pytest.approx(0.0035)


def test_ratio_1e3_counts_elements_over_one_permille():
    ref = np.ones(1000)
    got = ref * (1 + 2e-3)
    got[:100] = 1.0                                                      # 100 个精确，900 个超千分位
    r = compare(got, ref, LOOSE)
    assert r.ratio_1e3 == pytest.approx(0.9) and r.ratio_5e3 == 0.0


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
def test_one_ulp_in_each_dtype(dtype):
    if dtype == "fp32":
        a, b = np.float32(1.0), np.nextafter(np.float32(1.0), np.float32(2.0))
    elif dtype == "fp16":
        a, b = np.float16(1.0), np.nextafter(np.float16(1.0), np.float16(2.0))
    else:
        a, b = np.float32(1.0), np.float32(1.0) + 2**-7                 # bf16 在 1.0 附近的间隔是 2^-7
    d = ulp_distance(np.array([float(a)]), np.array([float(b)]), dtype)
    assert d[0] == pytest.approx(1.0)


def test_ulp_scales_with_dtype_spacing():
    """同一个 fp32 间隔，按 fp16 的间隔计只有 1/8192 ULP：ULP 数必须跟着被测精度走。"""
    a = np.array([1.0])
    b = np.array([1.0 + 2**-10])                                         # 1.0 附近 fp16 的间隔是 2^-10 = 8192 个 fp32 ULP
    assert ulp_distance(a, b, "fp16")[0] == pytest.approx(1.0)
    assert ulp_distance(a, b, "fp32")[0] == pytest.approx(2**13)
    tiny = np.array([1.0 + 2**-20])                                      # 比 fp16 的分辨率还小：按 fp16 计是 0 个 ULP
    assert ulp_distance(a, tiny, "fp16")[0] == 0.0 and ulp_distance(a, tiny, "fp32")[0] == pytest.approx(2**3)


def test_to_np64_accepts_every_container():
    assert to_np64([1, 2]).dtype == np.float64 and to_np64(np.float16(1)).dtype == np.float64
    assert to_np64(np.array([True, False])).tolist() == [1.0, 0.0]


def test_compare_takes_low_precision_numpy_input():
    ref = np.array([1.0, 2.0, 3.0])
    got = ref.astype(np.float16)
    r = compare(got, ref, Tolerance(atol=1e-6, rtol=0.0), dtype="fp16")
    assert r.verdict == "EXACT" and r.max_ulp == 0.0


TABLE = {"default": {"fp32": {"atol": 1e-5, "rtol": 1e-5}, "fp16": {"atol": 1e-2, "rtol": 1e-2}, "bf16": {"atol": 1e-1, "rtol": 1e-1}},
         "overrides": {"matmul/mlx/fp32": {"atol": 2e-3, "rtol": 1e-2, "basis": "lognormal_3sigma", "n": 200}}}


def test_tol_for_prefers_override_and_collects_basis_into_note():
    t = tol_for(TABLE, "matmul", "mlx", "fp32")
    assert (t.atol, t.rtol) == (2e-3, 1e-2) and "basis=lognormal_3sigma" in t.note and "n=200" in t.note


def test_tol_for_falls_back_to_dtype_default():
    t = tol_for(TABLE, "softmax", "mlx", "fp16")
    assert (t.atol, t.rtol) == (1e-2, 1e-2) and t.note == "" and t.allowed_ratio == 0.0

"""metal_ops.py — 手写 Metal kernel（冒充「厂商自研算子」）及其变异体。

三个算子：softmax（逐行，三段 kernel）、rms_norm（逐行）、matmul（朴素逐元素）。
内部一律用 float 计算与累加，只在读写时转成被测 dtype——这是算子库的常规做法。

mutant 参数注入缺陷，供变异测试证明「框架抓得到 bug」：
  softmax_no_max       softmax 没减最大值：大 logits 直接 exp → 溢出
  rms_norm_eps_outside RMSNorm 的 eps 加在 rsqrt 外面：微小输入下结果差一个量级
  matmul_fp16_acc      matmul 用 fp16 累加：误差随 K 增长
  rms_norm_tail_oob    按 16 对齐读尾部：把下一行的数据算进本行
"""
from __future__ import annotations

import mlx.core as mx

MUTANTS = {
    "softmax_no_max": dict(
        op="softmax", catching="large", benign="random",
        desc="softmax 未减最大值：大 logits 直接 exp → 溢出 NaN",
        caught_by="边界值（极大输入）"),
    "rms_norm_eps_outside": dict(
        op="rms_norm", catching="tiny", benign="random",
        desc="RMSNorm 的 eps 加在 rsqrt 外面：微小输入下结果差一个量级",
        caught_by="边界值（极小输入）"),
    "matmul_fp16_acc": dict(
        op="matmul", catching="random", benign=None,
        desc="matmul 用 fp16 累加：误差随 K 增长",
        caught_by="容差（任意 K ≥ 16）"),
    "rms_norm_tail_oob": dict(
        op="rms_norm", catching="odd_shape", benign="random",
        desc="按 16 对齐读尾部：把下一行数据算进本行，N 不是 16 倍数时必错",
        caught_by="形状（非对齐尾块）"),
}

_KERNELS: dict[str, object] = {}


def _kernel(name: str, inputs: list[str], outputs: list[str], source: str):
    key = f"{name}|{','.join(inputs)}|{','.join(outputs)}|{source}"
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs, source=source)
    return _KERNELS[key]


def softmax(x: mx.array, mutant: str | None = None) -> mx.array:
    """逐行 softmax：行最大值 → exp(x − max) 的行和 → 归一化。三段各一次 kernel 启动。"""
    M, N = x.shape
    no_max = mutant == "softmax_no_max"
    rowmax = _kernel("qa_rowmax", ["x"], ["out"], """
        uint row = thread_position_in_grid.x;
        if (row >= M) return;
        out[row] = 0.0f;
    """ if no_max else """
        uint row = thread_position_in_grid.x;
        if (row >= M) return;
        float m = -1.0f / 0.0f;
        for (uint j = 0; j < N; j++) { m = metal::max(m, static_cast<float>(x[row * N + j])); }
        out[row] = m;
    """)(inputs=[x], template=[("T", x.dtype), ("M", M), ("N", N)], grid=(M, 1, 1), threadgroup=(32, 1, 1),
         output_shapes=[(M, 1)], output_dtypes=[mx.float32])[0]
    expsum = _kernel("qa_expsum", ["x", "m"], ["out"], """
        uint row = thread_position_in_grid.x;
        if (row >= M) return;
        float s = 0.0f;
        for (uint j = 0; j < N; j++) { s += metal::exp(static_cast<float>(x[row * N + j]) - m[row]); }
        out[row] = s;
    """)(inputs=[x, rowmax], template=[("T", x.dtype), ("M", M), ("N", N)], grid=(M, 1, 1), threadgroup=(32, 1, 1),
          output_shapes=[(M, 1)], output_dtypes=[mx.float32])[0]
    return _kernel("qa_softmax_norm", ["x", "m", "s"], ["y"], """
        uint i = thread_position_in_grid.x;
        if (i >= TOTAL) return;
        uint row = i / N;
        y[i] = T(metal::exp(static_cast<float>(x[i]) - m[row]) / s[row]);
    """)(inputs=[x, rowmax, expsum], template=[("T", x.dtype), ("N", N), ("TOTAL", M * N)],
          grid=(M * N, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(M, N)], output_dtypes=[x.dtype])[0]


def rms_norm(x: mx.array, w: mx.array, eps: float = 1e-6, mutant: str | None = None) -> mx.array:
    """逐行 RMSNorm：inv = rsqrt(mean(x²) + eps)，y = x · inv · w。"""
    M, N = x.shape
    if mutant == "rms_norm_tail_oob":
        # 缺陷设定：kernel 假设每行都补齐到 16 的倍数，Runtime 却没有补——读到下一行的数据。
        # 为了不真的越界（GPU 访问越界会直接崩），Python 侧多垫一行 0，模拟「缓冲区后面还有别人」。
        x = mx.concatenate([x, mx.zeros((1, N), x.dtype)], axis=0)
    inv = "metal::rsqrt(ss / N) + eps" if mutant == "rms_norm_eps_outside" else "metal::rsqrt(ss / N + eps)"
    bound = "NPAD" if mutant == "rms_norm_tail_oob" else "N"
    return _kernel("qa_rmsnorm", ["x", "w", "eps"], ["y"], f"""
        uint row = thread_position_in_grid.x;
        if (row >= M) return;
        float ss = 0.0f;
        for (uint j = 0; j < {bound}; j++) {{ float v = static_cast<float>(x[row * N + j]); ss += v * v; }}
        float inv = {inv};
        for (uint j = 0; j < N; j++) {{ y[row * N + j] = T(static_cast<float>(x[row * N + j]) * inv * static_cast<float>(w[j])); }}
    """)(inputs=[x, w, eps], template=[("T", x.dtype), ("M", M), ("N", N), ("NPAD", (N + 15) // 16 * 16)],
          grid=(M, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(M, N)], output_dtypes=[x.dtype])[0]


def matmul(a: mx.array, b: mx.array, mutant: str | None = None) -> mx.array:
    """朴素 matmul：一个线程算一个输出元素，沿 K 循环累加（ACC = float 正确，half 是变异体）。"""
    M, K = a.shape
    _, N = b.shape
    acc_dtype = mx.float16 if mutant == "matmul_fp16_acc" else mx.float32
    return _kernel("qa_matmul", ["a", "b"], ["y"], """
        uint i = thread_position_in_grid.x;
        if (i >= MN) return;
        uint r = i / N, c = i % N;
        ACC acc = 0;
        for (uint kk = 0; kk < K; kk++) {
            acc += static_cast<ACC>(static_cast<float>(a[r * K + kk]) * static_cast<float>(b[kk * N + c]));
        }
        y[i] = T(acc);
    """)(inputs=[a, b], template=[("T", a.dtype), ("ACC", acc_dtype), ("K", K), ("N", N), ("MN", M * N)],
          grid=(M * N, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(M, N)], output_dtypes=[a.dtype])[0]

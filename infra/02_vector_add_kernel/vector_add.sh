#!/usr/bin/env bash
# =============================================================================
# 02 · 第一个 Metal Kernel —— 向量加法：CPU / MLX 算子 / 手写 Kernel 三方对垒
#
# 用法：./vector_add.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 metal_kernel 能力可用
#   observe 三方基准 + 正确性验证
#   clean   清 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

do_apply() {
    step "apply" "校验自定义 Metal Kernel 能力（mx.fast.metal_kernel）"
    "$(ensure_llmlab_env)" -c "from mlx.core.fast import metal_kernel; print('metal_kernel ✓')"
}

do_observe() {
    local env_py
    env_py="$(ensure_llmlab_env)"
    mkdir -p "$TMP"

    step "observe" "向量加法三方对垒：CPU / MLX 算子 / 手写 Metal Kernel"
    echo "[看什么] GPU 相对 CPU 的带宽优势；手写 Kernel 与框架内置算子的速度差"
    "$env_py" demo_vector_add.py configs/vector_add.yaml
}

do_clean() {
    step "clean" "清理 tmp/"
    rm -rf "$TMP"
}

main() {
    local target="${1:-all}"
    case "${target}" in
        apply)   do_apply ;;
        observe) do_observe ;;
        clean)   do_clean ;;
        all)     do_apply; do_observe ;;
        *) echo "可用: apply | observe | clean | all" >&2; exit 1 ;;
    esac
}

main "$@"

#!/usr/bin/env bash
# =============================================================================
# 04 · GEMM 优化 —— 从朴素三重循环到 Metal 分块内核，访存模式决定一切
#
# 用法：./gemm.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验环境
#   observe 朴素循环 vs CPU BLAS vs GPU 广播 vs mx.matmul → 实验卡
#   clean   清 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

do_apply() {
    step "apply" "校验环境（mlx + numpy）"
    "$(ensure_llmlab_env)" -c "import mlx.core, numpy; print('✓')"
}

do_observe() {
    local env_py
    env_py="$(ensure_llmlab_env)"
    mkdir -p "$TMP"

    step "observe" "GEMM 四种实现对比（朴素 256³ / BLAS / GPU 广播 / mx.matmul 1024³）"
    echo "[看什么] 朴素循环与 BLAS 的数量级差距；无分块广播版为何被内存掐死"
    "$env_py" demo_gemm.py configs/gemm.yaml "$HANDSON_ROOT/results/gemm_card.md"
    echo
    sed -n '/| 实现/,/^$/p' "$HANDSON_ROOT/results/gemm_card.md"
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

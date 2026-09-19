#!/usr/bin/env bash
# =============================================================================
# 03 · 并行归约 —— 串行依赖的求和如何在 GPU 上并行：两段式树形归约
#
# 用法：./reduction.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 metal_kernel 可用
#   observe NumPy / mx.sum / 手写两段归约 三方对比
#   clean   清 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

do_apply() {
    step "apply" "校验 metal_kernel 能力"
    "$(ensure_llmlab_env)" -c "from mlx.core.fast import metal_kernel; print('metal_kernel ✓')"
}

do_observe() {
    local env_py
    env_py="$(ensure_llmlab_env)"
    mkdir -p "$TMP"

    step "observe" "归约三方对比：NumPy / mx.sum / 手写两段归约"
    echo "[看什么] 有效带宽；求和结果在浮点误差内是否一致"
    "$env_py" demo_reduction.py configs/reduction.yaml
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

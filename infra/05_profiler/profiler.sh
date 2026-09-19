#!/usr/bin/env bash
# =============================================================================
# 05 · 性能分析 —— torch.profiler 解剖 Transformer Block（Nsight 的 Mac 等价路径）
#
# 用法：./profiler.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 torch MPS 可用
#   observe 采样前向 → Chrome trace + 热点算子表 → results/profiler_card.md
#   clean   清 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

do_apply() {
    step "apply" "校验 torch MPS 可用"
    "$(ensure_llmlab_env)" -c "import torch; assert torch.backends.mps.is_available(); print('MPS ✓')"
}

do_observe() {
    local env_py
    env_py="$(ensure_llmlab_env)"
    mkdir -p "$TMP"

    step "observe" "采样 Transformer Block 前向（Nsight 的 Mac 等价路径）"
    echo "[看什么] 设备耗时大头是不是大矩阵乘；CPU 侧调度占了多少"
    "$env_py" demo_profiler.py configs/profiler.yaml "$HANDSON_ROOT/results"
    echo
    sed -n '/## 解读要点/,$p' "$HANDSON_ROOT/results/profiler_card.md"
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

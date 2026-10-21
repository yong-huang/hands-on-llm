#!/usr/bin/env bash
# =============================================================================
# 09 · 分块 Attention（FlashAttention 思想）—— online softmax 省内存实证
#
# 用法：./flash_attn.sh [apply|observe|clean|all]   （默认 all）
#   apply   8K 峰值内存对照（CPU profiler）+ fp32 双设备 allclose + MPS 延迟表
#           → 报告落盘仓库根 results/
#   observe 重跑断言（约 1 分钟）
#   clean   删除报告
#
# 产出模块：engine/minivll/flash_attn.py（教学版；生产速度属 SDPA/融合内核）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

MODEL_REPO="Qwen/Qwen3-0.6B"
REPORT="$HANDSON_ROOT/results/engine_09_flash_attn_card.md"
export PYTHONPATH="$HANDSON_ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "8K 对照全套（峰值内存 + allclose + 延迟表，约 1 分钟）"
    local env_py
    env_py=$(llm_python)
    "$env_py" flash_attn_lab.py --out "$REPORT" | tail -6

    step "apply" "产出物归档"
    echo "分块 attention 报告: $REPORT"
}

do_observe() {
    step "observe" "重跑断言（约 1 分钟）"
    local env_py
    env_py=$(llm_python)
    "$env_py" flash_attn_lab.py --out /dev/null | tail -3
}

do_clean() {
    step "clean" "删除报告"
    rm -f "$REPORT"
    echo "已删除 $(basename "$REPORT")；minivll/flash_attn.py 是引擎模块，不删"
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

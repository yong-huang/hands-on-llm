#!/usr/bin/env bash
# =============================================================================
# 13 · Continuous Batch Scheduler —— 50 泊松请求的调度全生命周期
#
# 用法：./scheduler_lab.sh [apply|observe|clean|all]   （默认 all）
#   apply   调度模拟（MockModel + 真实块池记账）→ 三断言 + 时间线图
#           → 报告与图落盘 results/
#   observe 重跑断言（秒级）
#   clean   删除报告与时间线图
#
# 产出模块：engine/minivll/scheduler.py（实验 15 的 AsyncEngine 核心件）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/engine_13_scheduler_card.md"
TIMELINE="$HANDSON_ROOT/results/engine_13_timeline.png"
export PYTHONPATH="$HANDSON_ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "调度模拟（MockModel + 真实块池，约 10 秒）"
    local env_py
    env_py=$(llm_python)
    "$env_py" scheduler_lab.py --out "$REPORT" --timeline "$TIMELINE" | tail -6

    step "apply" "产出物归档"
    echo "调度报告: $REPORT"
    echo "时间线图: $TIMELINE"
}

do_observe() {
    step "observe" "重跑断言（秒级）"
    local env_py
    env_py=$(llm_python)
    "$env_py" scheduler_lab.py --out /dev/null --timeline /dev/null | tail -3
}

do_clean() {
    step "clean" "删除报告与时间线图"
    rm -f "$REPORT" "$TIMELINE"
    echo "已删除 $(basename "$REPORT") 与 $(basename "$TIMELINE")；minivll/scheduler.py 是引擎模块，不删"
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

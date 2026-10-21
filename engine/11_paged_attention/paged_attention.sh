#!/usr/bin/env bash
# =============================================================================
# 11 · ⛓️ PagedAttention —— BlockManager + 分页 KV：vLLM 灵魂的第一块拼图
#
# 用法：./paged_attention.sh [apply|observe|clean|all]   （默认 all）
#   apply   万次压测守恒 + 乱序 block table 单测 + 分页/朴素 greedy parity
#           → 报告落盘仓库根 results/
#   observe 重跑断言（约 1 分钟）
#   clean   删除报告
#
# 产出模块：engine/minivll/block_manager.py（实验 12 的 CoW 在块粒度上实现）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

MODEL_REPO="Qwen/Qwen3-0.6B"
REPORT="$HANDSON_ROOT/results/engine_11_paged_card.md"
export PYTHONPATH="$HANDSON_ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "确保 $MODEL_REPO 就位"
    local model_dir env_py
    model_dir=$(ensure_modelscope_model "$MODEL_REPO")
    env_py=$(llm_python)

    step "apply" "压测 + 乱序单测 + parity（约 1 分钟）"
    "$env_py" paged_lab.py "$model_dir" --out "$REPORT" | tail -6

    step "apply" "产出物归档"
    echo "PagedAttention 报告: $REPORT"
}

do_observe() {
    step "observe" "重跑断言（约 1 分钟）"
    local model_dir env_py
    model_dir="$MODELS_DIR/${MODEL_REPO##*/}"
    env_py=$(llm_python)
    "$env_py" paged_lab.py "$model_dir" --out /dev/null | tail -3
}

do_clean() {
    step "clean" "删除报告"
    rm -f "$REPORT"
    echo "已删除 $(basename "$REPORT")；minivll/block_manager.py 是引擎模块，不删"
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

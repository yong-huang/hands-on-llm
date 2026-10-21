#!/usr/bin/env bash
# =============================================================================
# 04 · GQA Attention —— 朴素全矩阵版：手写注意力子层与 HF eager 逐位对齐
#
# 用法：./gqa_attention.sh [apply|observe|clean|all]   （默认 all）
#   apply   灌入第 0 层真实权重 → prefill vs HF eager 对照（atol=1e-4）
#           → reshape 单测 → decode 单步自洽 → 报告落盘 results/
#   observe 重跑对照（秒级，不重训）
#   clean   删除报告，回到实验前状态
#
# 产出模块：engine/minivll/attention.py（实验 05 组装 28 层的注意力件）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

MODEL_REPO="Qwen/Qwen3-0.6B"
REPORT="$HANDSON_ROOT/results/engine_04_attention_card.md"
export PYTHONPATH="$HANDSON_ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "确保 $MODEL_REPO 就位"
    local model_dir env_py
    model_dir=$(ensure_modelscope_model "$MODEL_REPO")
    env_py=$(llm_python)

    step "apply" "三算子对照 + decode 自洽（fp32 CPU，约十秒）"
    "$env_py" attention_lab.py "$model_dir" --out "$REPORT" | tail -6

    step "apply" "产出物归档"
    echo "注意力对照报告: $REPORT"
}

do_observe() {
    step "observe" "重跑对照（秒级，同一份权重与种子）"
    local model_dir env_py
    model_dir="$MODELS_DIR/${MODEL_REPO##*/}"
    env_py=$(llm_python)
    "$env_py" attention_lab.py "$model_dir" --out /dev/null | tail -3
}

do_clean() {
    step "clean" "删除对照报告"
    rm -f "$REPORT"
    echo "已删除 $(basename "$REPORT")；minivll/attention.py 是引擎模块，不删"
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

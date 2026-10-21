#!/usr/bin/env bash
# =============================================================================
# 14 · Varlen 批前向 —— ModelRunner：8 序列一次 forward（padding-free）
#
# 用法：./varlen_batch.sh [apply|observe|clean|all]   （默认 all）
#   apply   fp32 正确性（批/逐条 teacher-forced 对照）+ MPS bf16 吞吐
#           → 报告落盘仓库根 results/
#   observe 重跑断言（约 1 分钟）
#   clean   删除报告
#
# 产出模块：engine/minivll/model_runner.py（实验 15 的 AsyncEngine 计算核）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

MODEL_REPO="Qwen/Qwen3-0.6B"
REPORT="$HANDSON_ROOT/results/engine_14_varlen_card.md"
export PYTHONPATH="$HANDSON_ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "确保 $MODEL_REPO 就位"
    local model_dir env_py
    model_dir=$(ensure_modelscope_model "$MODEL_REPO")
    env_py=$(llm_python)

    step "apply" "fp32 正确性 + MPS 吞吐（约 1 分钟）"
    "$env_py" varlen_lab.py "$model_dir" --out "$REPORT" | tail -6

    step "apply" "产出物归档"
    echo "varlen 批前向报告: $REPORT"
}

do_observe() {
    step "observe" "重跑断言（约 1 分钟）"
    local model_dir env_py
    model_dir="$MODELS_DIR/${MODEL_REPO##*/}"
    env_py=$(llm_python)
    "$env_py" varlen_lab.py "$model_dir" --out /dev/null | tail -3
}

do_clean() {
    step "clean" "删除报告"
    rm -f "$REPORT"
    echo "已删除 $(basename "$REPORT")；minivll/model_runner.py 是引擎模块，不删"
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

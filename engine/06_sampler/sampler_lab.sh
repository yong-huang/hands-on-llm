#!/usr/bin/env bash
# =============================================================================
# 06 · 采样器全家桶 —— 处理器链 + 可复现采样：生成策略的全部机制
#
# 用法：./sampler_lab.sh [apply|observe|clean|all]   （默认 all）
#   apply   单元断言（min-p/top-p/penalty/退化贪心）→ 复现性 3 遍（合成 + 端到端）
#           → 报告落盘仓库根 results/
#   observe 重跑断言（秒级，端到端部分约 2s）
#   clean   删除报告
#
# 产出模块：engine/minivll/sampler.py（实验 07 起 API 服务的采样参数后端）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

MODEL_REPO="Qwen/Qwen3-0.6B"
REPORT="$HANDSON_ROOT/results/engine_06_sampler_card.md"
export PYTHONPATH="$HANDSON_ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "确保 $MODEL_REPO 就位"
    local model_dir env_py
    model_dir=$(ensure_modelscope_model "$MODEL_REPO")
    env_py=$(llm_python)

    step "apply" "八项断言：单测 ×5 + 复现性 ×2 + 采样≠贪心"
    "$env_py" sampler_lab.py "$model_dir" --out "$REPORT" | tail -6

    step "apply" "产出物归档"
    echo "采样器报告: $REPORT"
}

do_observe() {
    step "observe" "重跑断言（约 3s）"
    local model_dir env_py
    model_dir="$MODELS_DIR/${MODEL_REPO##*/}"
    env_py=$(llm_python)
    "$env_py" sampler_lab.py "$model_dir" --out /dev/null | tail -3
}

do_clean() {
    step "clean" "删除报告"
    rm -f "$REPORT"
    echo "已删除 $(basename "$REPORT")；minivll/sampler.py 是引擎模块，不删"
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

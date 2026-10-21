#!/usr/bin/env bash
# =============================================================================
# 10 · Weight-only 量化 —— RTN int8/int4 亲手量化：体积、质量、速度三角
#
# 用法：./quantize.sh [apply|observe|clean|all]   （默认 all）
#   apply   导出 int8/int4 safetensors → du 体积断言 → 20 prompt 双口径质量
#           → 速度微基准 → 报告落盘仓库根 results/
#   observe 重跑断言（约 2 分钟）
#   clean   删除报告与量化产物
#
# 产出模块：engine/minivll/quantize.py（量化/反量化/导出/加载）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

MODEL_REPO="Qwen/Qwen3-0.6B"
REPORT="$HANDSON_ROOT/results/engine_10_quant_card.md"
export PYTHONPATH="$HANDSON_ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "确保 $MODEL_REPO 就位"
    local model_dir env_py
    model_dir=$(ensure_modelscope_model "$MODEL_REPO")
    env_py=$(llm_python)

    step "apply" "导出 + 体积断言 + 双口径质量 + 速度表（约 2 分钟）"
    "$env_py" quant_lab.py "$model_dir" --out "$REPORT" | tail -6

    step "apply" "产出物归档"
    echo "量化报告: $REPORT"
    echo "量化权重: artifacts/qwen3_06b_int{8,4}.safetensors"
}

do_observe() {
    step "observe" "重跑断言（约 2 分钟）"
    local model_dir env_py
    model_dir="$MODELS_DIR/${MODEL_REPO##*/}"
    env_py=$(llm_python)
    "$env_py" quant_lab.py "$model_dir" --out /dev/null | tail -3
}

do_clean() {
    step "clean" "删除报告与量化产物"
    rm -f "$REPORT" artifacts/qwen3_06b_int8.safetensors artifacts/qwen3_06b_int4.safetensors
    echo "已删除报告与 artifacts/ 下量化权重；minivll/quantize.py 是引擎模块，不删"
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

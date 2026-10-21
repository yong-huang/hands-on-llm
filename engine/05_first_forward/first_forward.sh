#!/usr/bin/env bash
# =============================================================================
# 05 · ⛓️ 完整前向与第一句话 —— 28 层组装成手写 Qwen3ForCausalLM，跑出第一句中文
#
# 用法：./first_forward.sh [apply|observe|clean|all]   （默认 all）
#   apply   CLI 第一句话（验收①）→ logits bf16 对照（②a）→ 100 token 贪心一致（②b）
#           → 报告落盘仓库根 results/
#   observe 重跑对照与 CLI（约 10s）
#   clean   删除报告
#
# 产出模块：engine/minivll/model.py + generate_cli.py（实验 07-20 全部踩在这个地基上）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

MODEL_REPO="Qwen/Qwen3-0.6B"
REPORT="$HANDSON_ROOT/results/engine_05_forward_card.md"
export PYTHONPATH="$HANDSON_ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "确保 $MODEL_REPO 就位"
    local model_dir env_py
    model_dir=$(ensure_modelscope_model "$MODEL_REPO")
    env_py=$(llm_python)

    step "apply" "验收①：CLI 第一句话（python -m minivll.generate_cli）"
    "$env_py" -m minivll.generate_cli --model "$model_dir" --prompt "你好" | sed 's/^/  模型回复: /'

    step "apply" "验收②：logits bf16 对照 + 100 token 贪心一致（vs HF eager）"
    "$env_py" forward_lab.py "$model_dir" --out "$REPORT" | tail -6

    step "apply" "产出物归档"
    echo "完整前向对照报告: $REPORT"
}

do_observe() {
    step "observe" "重跑 CLI 与对照（约 10s）"
    local model_dir env_py
    model_dir="$MODELS_DIR/${MODEL_REPO##*/}"
    env_py=$(llm_python)
    "$env_py" -m minivll.generate_cli --model "$model_dir" --prompt "你好" | sed 's/^/  模型回复: /'
    "$env_py" forward_lab.py "$model_dir" --out /dev/null | tail -3
}

do_clean() {
    step "clean" "删除对照报告"
    rm -f "$REPORT"
    echo "已删除 $(basename "$REPORT")；minivll/model.py 与 generate_cli.py 是引擎模块，不删"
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

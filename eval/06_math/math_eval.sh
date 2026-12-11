#!/usr/bin/env bash
# =============================================================================
# 06 · 数学推理三口径 —— 直答 / CoT / CoT+self-consistency（GSM8K 100 题）
#
# 用法：./math_eval.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 venv 与前置（01 注册表 / 02 题库 / 03 判分器）
#   observe 三口径全矩阵（3 模型 × 100 题 × 7 次请求，约 70-90 分钟）→
#           数据卡 results/eval_06_math_card.md
#   clean   清 tmp/；数据卡保留
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA_ROOT="$HANDSON_ROOT/qa"
REPORT="$HANDSON_ROOT/results/eval_06_math_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "校验环境与前置三件"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import httpx, yaml, mlx_lm" 2>/dev/null || { echo "错误：缺 httpx / pyyaml / mlx-lm" >&2; exit 1; }
    [[ -f ../01_model_inventory/configs/models.yaml ]] || { echo "错误：缺 eval/01 注册表" >&2; exit 1; }
    [[ -f ../02_dataset_audit/data/gsm8k.jsonl ]] || { echo "错误：缺 eval/02 题库" >&2; exit 1; }
    [[ -f ../03_graders/graders.py ]] || { echo "错误：缺 eval/03 判分器" >&2; exit 1; }
    echo "前置三件就位"
}

do_observe() {
    local env_py rc
    env_py="$(llm_python)"
    mkdir -p "$TMP"
    step "observe" "三口径全矩阵：直答 / CoT / CoT+SC(5)"
    echo "[看什么] CoT−直答 与 SC−CoT 两列增益；SC 温度 0.7 是口径定义的一部分（采样多样性）"
    set +e
    PYTHONPATH="$QA_ROOT:$HANDSON_ROOT/eval/03_graders" "$env_py" -u math_eval.py \
        --config configs/math.yaml --card "$REPORT" --tmp "$TMP" \
        > "$TMP/math.log" 2>&1
    rc=$?
    set -e
    grep -vE '^\s*[0-9]+%\|' "$TMP/math.log" | tail -25 || true
    [[ "${rc}" -eq 0 ]] || { echo "错误：评测未过（exit=${rc}）" >&2; exit "${rc}"; }

    step "observe" "数据卡要点"
    sed -n '/^## 二/,/^## 三/p' "$REPORT" | sed '$d'
    echo "完整数据卡: $REPORT"
}

do_clean() {
    step "clean" "清理 tmp/；数据卡保留"
    rm -rf "$TMP"
    echo "已清理 ${TMP}/（${REPORT} 保留）"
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

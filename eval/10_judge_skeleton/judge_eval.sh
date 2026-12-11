#!/usr/bin/env bash
# =============================================================================
# 10 · LLM-as-judge 骨架 —— 候选模型答卷 + judge 四维评审 + 一致性
# 用法：./judge_eval.sh [apply|observe|clean|all]   （默认 all）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh
QA_ROOT="$HANDSON_ROOT/qa"
REPORT="$HANDSON_ROOT/results/eval_10_judge_card.md"
TMP="tmp"
step() { echo; echo "=====> [$1] $2"; }
do_apply() {
    step "apply" "校验 venv 与前置"
    "$(ensure_llmlab_env)" -c "import httpx, yaml, mlx_lm" 2>/dev/null || { echo "错误：缺依赖" >&2; exit 1; }
    [[ -f ../07_item_quality/data/selected_100.jsonl ]] || { echo "错误：缺 eval/07 精选题库" >&2; exit 1; }
    echo "前置就位"
}
do_observe() {
    local env_py rc
    env_py="$(llm_python)"; mkdir -p "$TMP"
    step "observe" "答卷生成 + judge 四维评审"
    set +e
    PYTHONPATH="$QA_ROOT:$HANDSON_ROOT/eval/03_graders" "$env_py" -u judge_eval.py \
        --config configs/judge.yaml --card "$REPORT" --tmp "$TMP" > "$TMP/judge.log" 2>&1
    rc=$?; set -e
    grep -vE '^\s*[0-9]+%\|' "$TMP/judge.log" | tail -20 || true
    [[ "$rc" -eq 0 ]] || { echo "错误：评测未过（exit=$rc）" >&2; exit "$rc"; }
    step "observe" "数据卡要点"
    sed -n '/^## 二/,/^## 三/p' "$REPORT" | sed '$d'
    echo "完整数据卡: $REPORT"
}
do_clean() { step "clean" "清理 tmp/"; rm -rf "$TMP"; echo "已清理 ${TMP}/"; }
main() {
    local target="${1:-all}"
    case "$target" in
        apply) do_apply ;; observe) do_observe ;; clean) do_clean ;;
        all) do_apply; do_observe ;;
        *) echo "可用: apply | observe | clean | all" >&2; exit 1 ;;
    esac
}
main "$@"

#!/usr/bin/env bash
# =============================================================================
# 09 · 便宜指标与任务分 —— ppl 与精选题库准确率的相关性边界
# 用法：./ppl_task.sh [apply|observe|clean|all]   （默认 all）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA_ROOT="$HANDSON_ROOT/qa"
REPORT="$HANDSON_ROOT/results/eval_09_ppl_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "校验环境与前置：venv / 注册表 / 精选题库（eval/07）"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import httpx, yaml, mlx_lm" 2>/dev/null || { echo "错误：缺依赖" >&2; exit 1; }
    [[ -f ../07_item_quality/data/selected_100.jsonl ]] || { echo "错误：缺 eval/07 精选题库" >&2; exit 1; }
    echo "前置就位"
}

do_observe() {
    local env_py rc
    env_py="$(llm_python)"
    mkdir -p "$TMP"
    step "observe" "任务分（精选库 100 题 × 6 模型）+ ppl（滑窗困惑度）+ 相关分析"
    echo "[看什么] 同家族内 ppl 与准确率是否正相关；跨家族 ppl 反例"
    set +e
    PYTHONPATH="$QA_ROOT:$HANDSON_ROOT/eval/03_graders" "$env_py" -u ppl_task.py \
        --config configs/ppl_task.yaml --card "$REPORT" --tmp "$TMP" \
        > "$TMP/ppl_task.log" 2>&1
    rc=$?
    set -e
    grep -vE '^\s*[0-9]+%\|' "$TMP/ppl_task.log" | tail -25 || true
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

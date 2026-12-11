#!/usr/bin/env bash
# =============================================================================
# 07 · 题目质量与精选题库 —— 从 eval/05 的逐题判定里筛出 100 道能区分强弱模型的题
#
# 纯 CPU 分析：每题的难度 p（6 模型观测正确率）与区分度 D（高/低能力分组的均值差），
# 淘汰全员对/全员错/区分度不足/超长题（逐条带原因），分层精选 100 题入库。
# 产出 data/selected_100.jsonl 是后续实验（12 / 19 / 22）的共享载体。
#
# 用法：./item_quality.sh [apply|observe|clean|all]   （默认 all）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/eval_07_item_quality_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "校验 venv 与前置：eval/05 逐题判定 / 02 题库"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import yaml" 2>/dev/null || { echo "错误：缺 pyyaml" >&2; exit 1; }
    [[ -f ../05_knowledge/tmp/knowledge_results.jsonl ]] || {
        echo "错误：缺 eval/05 逐题判定（先跑实验 05）" >&2; exit 1; }
    echo "前置就位"
}

do_observe() {
    local env_py
    env_py="$(llm_python)"
    mkdir -p "$TMP"
    step "observe" "难度 / 区分度 / 淘汰 / 分层精选（纯 CPU，秒级）"
    echo "[看什么] 淘汰原因分布与三档配额达成；精选库是后续实验的共享载体"
    PYTHONPATH="$HANDSON_ROOT/qa" "$env_py" -u item_quality.py \
        --config configs/item_quality.yaml --card "$REPORT" --tmp "$TMP" 2>&1 | tail -15
    [[ -f data/selected_100.jsonl ]] || { echo "错误：精选库未生成" >&2; exit 1; }
    wc -l data/selected_100.jsonl data/rejected.jsonl

    step "observe" "数据卡要点"
    sed -n '/^## 二/,/^## 三/p' "$REPORT" | sed '$d'
    echo "完整数据卡: $REPORT"
}

do_clean() {
    step "clean" "清理 tmp/；data/（精选库）与数据卡保留"
    rm -rf "$TMP"
    echo "已清理 ${TMP}/（data/ 与 ${REPORT} 保留）"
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

#!/usr/bin/env bash
# =============================================================================
# 04 · ⛓️ 跑分引擎骨架 v1 —— 加载 → 推理 → 判分 → 汇总（01-03 的接线点）
#
# 被测对象取 eval/01 注册表、题目取 eval/02 题库、判分取 eval/03 判分器，引擎自己
# 只管「跑」：并发推理、断点续跑、确定性复验。首跑口径 Qwen3 三档 × GSM8K 50 题。
#
# 用法：./run_engine.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 venv、前置三件（01 注册表 / 02 题库 / 03 判分器）在位
#   observe 全量首跑 → 确定性复验（重跑对照文件逐条比对）→ 续跑演示
#           （在副本上删 20 条再补齐，补回须与主文件逐字一致）→ 数据卡
#           results/eval_04_first_run_card.md；串行口径约 10 分钟
#   clean   清 tmp/（结果 jsonl 与日志，均可重建）；数据卡保留
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA_ROOT="$HANDSON_ROOT/qa"
REPORT="$HANDSON_ROOT/results/eval_04_first_run_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "校验环境与前置三件：venv / 01 注册表 / 02 题库 / 03 判分器"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import httpx, yaml, mlx_lm" 2>/dev/null || { echo "错误：缺 httpx / pyyaml / mlx-lm" >&2; exit 1; }
    [[ -f ../01_model_inventory/configs/models.yaml ]] || { echo "错误：缺 eval/01 注册表" >&2; exit 1; }
    [[ -f ../02_dataset_audit/data/gsm8k.jsonl ]] || { echo "错误：缺 eval/02 题库（先跑实验 02）" >&2; exit 1; }
    [[ -f ../03_graders/graders.py ]] || { echo "错误：缺 eval/03 判分器" >&2; exit 1; }
    PYTHONPATH="$QA_ROOT:$HANDSON_ROOT/eval/03_graders" "$env_py" \
        -c "from framework import serving; from graders import grade_record" 2>/dev/null || {
        echo "错误：serving / graders 不可导入" >&2; exit 1; }
    echo "前置三件就位（注册表 / 题库 / 判分器），serving 与 graders 可导入"
}

do_observe() {
    local env_py rc
    env_py="$(llm_python)"
    mkdir -p "$TMP"

    step "observe" "全量首跑（断点续跑语义）+ 确定性复验"
    echo "[看什么] 每格判定齐全、确定性复验逐题一致——分数可复现是评测引擎的地基"
    set +e
    PYTHONPATH="$QA_ROOT:$HANDSON_ROOT/eval/03_graders" "$env_py" -u run_engine.py \
        --config configs/run.yaml --card "$REPORT" --tmp "$TMP" \
        > "$TMP/engine.log" 2>&1
    rc=$?
    set -e
    grep -vE '^\s*[0-9]+%\|' "$TMP/engine.log" | tail -30 || true
    [[ "${rc}" -eq 0 ]] || { echo "错误：首跑或确定性复验未过（exit=${rc}）" >&2; exit "${rc}"; }

    step "observe" "数据卡要点"
    sed -n '/^## 二/,/^## 三/p' "$REPORT" | sed '$d'
    echo "完整数据卡: $REPORT"
}

do_clean() {
    step "clean" "清理 tmp/（结果 jsonl 可由引擎重建）；数据卡保留"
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

#!/usr/bin/env bash
# =============================================================================
# 05 · 知识评测与选项偏置 —— 6 模型 × 中英两库 × 三口径（0shot 原序/轮换 + 5shot）
#
# 「模型答对了，是因为知道答案，还是因为猜中了位置？」本实验用选项轮换回答它：
# 同一道题把 A-D 内容按 seed 重排、标准答案字母同步改写，原序与轮换的分数差就是
# 选项位置偏置；few-shot 口径对照出示例题带来的增益。串行跑（实验 04 实测并发破坏
# 逐字复现，偏置差阈值 ±5 分经不起漂移）。
#
# 用法：./knowledge.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 venv / 前置（01 注册表 / 02 题库 / 03 判分器）/ 6 模型权重在位
#   observe 三口径全矩阵（约 30-45 分钟）→ 数据卡 results/eval_05_knowledge_card.md
#   clean   清 tmp/（结果 jsonl 可重建）；数据卡保留
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA_ROOT="$HANDSON_ROOT/qa"
REPORT="$HANDSON_ROOT/results/eval_05_knowledge_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "校验环境与前置：venv / 01 注册表 / 02 两库题库 / 03 判分器"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import httpx, yaml, mlx_lm" 2>/dev/null || { echo "错误：缺 httpx / pyyaml / mlx-lm" >&2; exit 1; }
    [[ -f ../01_model_inventory/configs/models.yaml ]] || { echo "错误：缺 eval/01 注册表" >&2; exit 1; }
    [[ -f ../02_dataset_audit/data/ceval.jsonl && -f ../02_dataset_audit/data/mmlu.jsonl ]] || {
        echo "错误：缺 eval/02 题库（ceval + mmlu）" >&2; exit 1; }
    "$env_py" - <<'PY'
import yaml, sys
from pathlib import Path
cfg = yaml.safe_load(Path('../01_model_inventory/configs/models.yaml').read_text())
cells = {c['id']: c for c in cfg['cells']}
need = ['q06-mlx-4bit', 'q17-mlx-4bit', 'q4b-mlx-4bit', 'glm-mlx-4bit', 'ds15-mlx-4bit', 'ds7-mlx-4bit']
missing = [m for m in need if m not in cells or cells[m].get('expect') != 'ok']
sys.exit(f"缺被测模型格: {missing}" if missing else print(f"6 个被测模型格全部 READY"))
PY
    echo "前置三件就位"
}

do_observe() {
    local env_py rc
    env_py="$(llm_python)"
    mkdir -p "$TMP"
    step "observe" "三口径全矩阵：0shot 原序 / 0shot 轮换 / 5shot 原序"
    echo "[看什么] 轮换自检（gold 分布均匀）；每模型的「轮换分差」列——±5 分以上即选项敏感"
    set +e
    PYTHONPATH="$QA_ROOT:$HANDSON_ROOT/eval/03_graders" "$env_py" -u knowledge_eval.py \
        --config configs/knowledge.yaml --card "$REPORT" --tmp "$TMP" \
        > "$TMP/knowledge.log" 2>&1
    rc=$?
    set -e
    grep -vE '^\s*[0-9]+%\|' "$TMP/knowledge.log" | tail -30 || true
    [[ "${rc}" -eq 0 ]] || { echo "错误：评测未过（exit=${rc}）" >&2; exit "${rc}"; }

    step "observe" "数据卡要点"
    sed -n '/^## 二/,/^## 三/p' "$REPORT" | sed '$d'
    sed -n '/^## 三/,$p' "$REPORT"
    echo "完整数据卡: $REPORT"
}

do_clean() {
    step "clean" "清理 tmp/（结果 jsonl 可重建）；数据卡保留"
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

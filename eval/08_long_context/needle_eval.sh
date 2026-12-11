#!/usr/bin/env bash
# =============================================================================
# 08 · 长上下文刻度 —— 大海捞针矩阵（深度 × 长度 → 命中率）
#
# 单针 20 格（2K/8K/16K/32K × 5 深度）+ 多针 6 格，双模型（llama q4 + mlx q4 对照）。
# 注意：32K 长度档的 prefill 较慢，全矩阵约 20-30 分钟。
#
# 用法：./needle_eval.sh [apply|observe|clean|all]   （默认 all）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA_ROOT="$HANDSON_ROOT/qa"
REPORT="$HANDSON_ROOT/results/eval_08_longctx_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "校验环境与被测模型（llama q4 + mlx q4）"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import httpx, yaml" 2>/dev/null || { echo "错误：缺 httpx / pyyaml" >&2; exit 1; }
    command -v llama-server >/dev/null || { echo "错误：缺 llama-server" >&2; exit 1; }
    "$env_py" - <<'PY'
import yaml, sys
from pathlib import Path
cfg = yaml.safe_load(Path('../01_model_inventory/configs/models.yaml').read_text())
cells = {c['id']: c for c in cfg['cells']}
for mid in ['q4b-llama-q4', 'q4b-mlx-4bit']:
    c = cells.get(mid)
    if not c or c.get('expect') != 'ok' or not Path(c['path']).expanduser().exists():
        sys.exit(f"缺被测模型格或权重: {mid}")
print("两个被测模型格就位")
PY
    echo "前置就位"
}

do_observe() {
    local env_py rc
    env_py="$(llm_python)"
    mkdir -p "$TMP"
    step "observe" "大海捞针矩阵：单针 20 格 + 多针 6 格 × 2 模型"
    echo "[看什么] MISS 是否集中在「长 × 中部深度」；32K 档的多针衰减"
    set +e
    PYTHONHASHSEED=0 PYTHONPATH="$QA_ROOT" "$env_py" -u needle_eval.py \
        --config configs/needle.yaml --card "$REPORT" --tmp "$TMP" \
        > "$TMP/needle.log" 2>&1
    rc=$?
    set -e
    grep -vE '^\s*[0-9]+%\|' "$TMP/needle.log" | tail -30 || true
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

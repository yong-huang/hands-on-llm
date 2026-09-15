#!/usr/bin/env bash
# =============================================================================
# 04 · 微调评估 —— 微调真的有用吗：领域变强、通用不遗忘
#
# 用法：./eval.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验底座、adapter（实验 03 产物）与评估集就绪
#   observe 基座 vs 微调模型：领域 10 题 + 通用 10 题 → results/finetune_eval_report.md
#   clean   清 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

conf() { python3 -c "
import sys, os, yaml
d = yaml.safe_load(open('configs/eval_sets.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(os.path.expanduser(d) if isinstance(d, str) else d)
" "$1"; }

model_dir() { python3 -c "
import os, yaml
print(os.path.expanduser(yaml.safe_load(open('../03_qlora_train/configs/qlora_train.yaml'))['model']))"; }

do_apply() {
    step "apply" "校验前置：底座 + 实验 03 的 adapter + 评估集"
    local m ad
    m="$(model_dir)"
    ad="../03_qlora_train/adapters"
    [[ -f "$m/config.json" ]] || { echo "错误：底座缺失 $m" >&2; exit 1; }
    [[ -d "$ad" ]] || { echo "错误：缺 $ad —— 先跑 ../03_qlora_train/qlora_train.sh" >&2; exit 1; }
    echo "✓ 底座与 adapter 就绪（$(du -h "$ad" | cut -f1)）"
}

do_observe() {
    local env_py m ad
    env_py="$(ensure_llmlab_env)"
    m="$(model_dir)"
    ad="../03_qlora_train/adapters"
    mkdir -p "$TMP"

    step "observe" "对比评测：领域 10 题 + 通用 10 题 × 基座/微调（约 2~4 分钟）"
    echo "[看什么] 领域题微调分是否更高；通用题是否出现回退（灾难性遗忘）"
    "$env_py" demo_eval.py "$m" "$ad" configs/eval_sets.yaml \
        "$HANDSON_ROOT/results/finetune_eval_report.md"
    echo
    sed -n '/## 总评/,/^## 明细/p' "$HANDSON_ROOT/results/finetune_eval_report.md" | head -8
}

do_clean() {
    step "clean" "清理 tmp/（评估报告在 results/，随仓库提交）"
    rm -rf "$TMP"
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

#!/usr/bin/env bash
# =============================================================================
# 04 · 性能基线卡 —— 把「快/慢」变成数字：prefill 与 decode 分离计时
#
# 用法：./perf_baseline.sh [apply|observe|clean|all]   （默认 all）
#   apply   备齐 3 个 4bit 对照模型（0.6B / 1.7B / 4B）
#   observe 跑 8 题基准（短/长 × 中/英/代码），生成 results/baseline_card.md
#   clean   基线卡是全系列对照组，默认保留；--force 连卡一起删
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }

MODELS='[
  {"name": "Qwen3-0.6B-4bit", "dir": "~/models/mlx/Qwen3-0.6B-4bit"},
  {"name": "Qwen3-1.7B-4bit", "dir": "~/models/mlx/Qwen3-1.7B-4bit"},
  {"name": "Qwen3-4B-Instruct-2507-4bit", "dir": "~/models/mlx/Qwen3-4B-Instruct-2507-4bit"}
]'

do_apply() {
    step "apply" "备齐 3 个 4bit 对照模型（同一 tokenizer 家族，只有规模不同）"
    ensure_mlx_model "Qwen3-0.6B-4bit" >/dev/null
    ensure_mlx_model "Qwen3-1.7B-4bit" >/dev/null
    ensure_mlx_model "Qwen3-4B-Instruct-2507-4bit" >/dev/null
    echo "三份权重就绪：$(du -sh ~/models/mlx | cut -f1)  ~/models/mlx/"
}

do_observe() {
    local env_py out
    env_py="$(ensure_llmlab_env)"
    out="$HANDSON_ROOT/results/baseline_card.md"
    mkdir -p "$HANDSON_ROOT/results"

    step "observe" "跑基准：3 模型 × 8 题（短/长 × 中/英/代码），约 2~3 分钟"
    echo "[看什么] TTFT 随题变长怎么涨；tok/s 随模型变大怎么降；峰值内存差在哪"
    "$env_py" demo_bench.py "$MODELS" configs/bench_prompts.yaml "$out"
    echo
    echo "基线卡（Markdown）↓ 与 $out"
    echo "------------------------------------------------------------"
    cat "$out"
}

do_clean() {
    step "clean" "处理基线卡"
    if [[ "${1:-}" == "--force" ]]; then
        rm -f "$HANDSON_ROOT/results/baseline_card.md"
        echo "已删除 results/baseline_card.md（重跑 observe 可再生成）"
    else
        echo "基线卡是全系列优化的对照组，默认保留。"
        echo "确要删除：./perf_baseline.sh clean --force"
    fi
}

main() {
    local target="${1:-all}"
    case "${target}" in
        apply)   do_apply ;;
        observe) do_observe ;;
        clean)   do_clean "${2:-}" ;;
        all)     do_apply; do_observe ;;
        *) echo "可用: apply | observe | clean | all" >&2; exit 1 ;;
    esac
}

main "$@"

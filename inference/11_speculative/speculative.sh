#!/usr/bin/env bash
# =============================================================================
# 11 · 投机解码 —— 小模型起草、大模型验证：加速比、接受率与负优化
#
# 用法：./speculative.sh [apply|observe|clean|all]   （默认 all）
#   apply   确保目标（4B）与草稿（0.6B）两份 MLX 4bit 权重就绪
#   observe 两类任务 × 直接/投机/大 k 三种模式 → results/speculative_card.md
#   clean   清 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

do_apply() {
    step "apply" "确保目标（Qwen3-4B）与草稿（Qwen3-0.6B）权重就绪"
    ensure_mlx_model "Qwen3-4B-Instruct-2507-4bit" >/dev/null
    ensure_mlx_model "Qwen3-0.6B-4bit" >/dev/null
    echo "目标：$(du -sh "$HOME/models/mlx/Qwen3-4B-Instruct-2507-4bit" | cut -f1)  " \
         "草稿：$(du -sh "$HOME/models/mlx/Qwen3-0.6B-4bit" | cut -f1)"
}

do_observe() {
    local env_py out
    env_py="$(ensure_llmlab_env)"
    out="$HANDSON_ROOT/results/speculative_card.md"
    mkdir -p "$TMP"

    step "observe" "投机解码对照：2 类任务 × 直接/k=4/k=24（temp=0，含输出等价性校验）"
    echo "[看什么] 加速比为正还是为负；接受率多少；输出是否与直接解码逐 token 一致"
    "$env_py" demo_speculative.py configs/speculative.yaml "$out"
    echo
    cat "$out"
}

do_clean() {
    step "clean" "清理 tmp/（加速卡在 results/，随仓库提交）"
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

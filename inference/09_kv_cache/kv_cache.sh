#!/usr/bin/env bash
# =============================================================================
# 09 · KV Cache 原理与实验 —— 把「长上下文为什么贵」算成一笔公式账
#
# 用法：./kv_cache.sh [apply|observe|clean|all]   （默认 all）
#   apply   确保 MLX 4bit 底座就绪（实验 02 产物）
#   observe 5 个上下文梯度实测内存与 prefill，对照理论公式 → results/kv_cache_card.md
#   clean   清 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

do_apply() {
    step "apply" "确保 MLX 4bit 底座就绪"
    ensure_mlx_model "Qwen3-4B-Instruct-2507-4bit" >/dev/null
    echo "就绪：$(du -sh "$HOME/models/mlx/Qwen3-4B-Instruct-2507-4bit" | cut -f1)"
}

do_observe() {
    local env_py model_dir
    env_py="$(ensure_llmlab_env)"
    model_dir="$(python3 -c "
import os, yaml
print(os.path.expanduser(yaml.safe_load(open('configs/kv_matrix.yaml'))['model_dir']))")"
    mkdir -p "$TMP"

    step "observe" "KV 账本：5 个上下文梯度（512 → 8192），约 3~5 分钟"
    echo "[看什么] KV 实测增量是否贴着理论线；TTFT 是否随 ctx 线性涨"
    "$env_py" demo_kv_bench.py "$model_dir" configs/kv_matrix.yaml \
        "$HANDSON_ROOT/results/kv_cache_card.md"
    echo
    cat "$HANDSON_ROOT/results/kv_cache_card.md"
}

do_clean() {
    step "clean" "清理 tmp/（账本在 results/，随仓库提交）"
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

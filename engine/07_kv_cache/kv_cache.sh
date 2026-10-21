#!/usr/bin/env bash
# =============================================================================
# 07 · KV Cache v1 与生成循环 —— 缓存收益对照与基线卡
#
# 用法：./kv_cache.sh [apply|observe|clean|all]   （默认 all）
#   apply   主档（MPS）512 token 有/无 cache 对照（验收①②）→ CPU 档 128 token
#           基线行 → 报告落盘仓库根 results/
#   observe 只跑 MPS 主档断言（约 1 分钟）
#   clean   删除报告
#
# 产出模块：engine/minivll/cache.py + generate.py（实验 08-20 的生成引擎正路）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

MODEL_REPO="Qwen/Qwen3-0.6B"
REPORT="$HANDSON_ROOT/results/engine_07_cache_card.md"
export PYTHONPATH="$HANDSON_ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "确保 $MODEL_REPO 就位"
    local model_dir env_py
    model_dir=$(ensure_modelscope_model "$MODEL_REPO")
    env_py=$(llm_python)

    step "apply" "MPS 512 token 对照 + CPU 128 token 基线（无 cache 路径是分钟级，请等待）"
    "$env_py" cache_lab.py "$model_dir" --out "$REPORT" | tail -6

    step "apply" "产出物归档"
    echo "KV cache 基线卡: $REPORT"
}

do_observe() {
    step "observe" "重跑完整断言（fp32 一致性 + 双档比例，约 3 分钟）"
    local model_dir env_py
    model_dir="$MODELS_DIR/${MODEL_REPO##*/}"
    env_py=$(llm_python)
    "$env_py" cache_lab.py "$model_dir" --out /dev/null | tail -3
}

do_clean() {
    step "clean" "删除报告"
    rm -f "$REPORT"
    echo "已删除 $(basename "$REPORT")；minivll/cache.py 与 generate.py 是引擎模块，不删"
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

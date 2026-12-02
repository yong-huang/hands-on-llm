#!/usr/bin/env bash
# =============================================================================
# 09 · 模型 × 引擎 × 精度 兼容性矩阵 —— 新模型、新精度接进来，怎么自动验
#
# 三种引擎（mlx_lm.server / llama-server / minivll）× 三个模型家族（Qwen3 / GLM-4 / DeepSeek 蒸馏）
# × 多种精度，共 21 格，每格自动走：加载 → 冒烟 → 一致性（对基准格）→ 答题 → 8K 大海捞针 → 性能。
# 结论分级 PASS / FAIL(步骤) / BLOCKED(原因) / UNSUPPORTED(架构不支持)。
#
# 用法：./compat.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验环境；缺的权重用 ModelScope 下载（约 17 GB，已下载的秒级跳过）；Qwen3-0.6B 的 8bit 版现场转换
#   observe 跑 21 格矩阵（约 20 分钟）→ 热力表 results/stackqa_09_compat_card.md
#   clean   清 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA="$(cd .. && pwd)"
REPORT="$HANDSON_ROOT/results/stackqa_09_compat_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }
fetch() {   # $1: ModelScope 仓库   $2: 本地目录   $3...: 只要哪些文件
    local repo="$1" dest="$2"; shift 2
    local env_py
    env_py="$(llm_python)"
    if compgen -G "$dest/*.safetensors" >/dev/null || compgen -G "$dest/*.gguf" >/dev/null; then
        echo "  已就位：$dest"
    else
        mkdir -p "$dest"
        echo "  下载：$repo → $dest"
        # modelscope 没有 __main__：命令行是 venv/bin/modelscope；只要部分文件用 --include（多个文件名当位置参数会被拼成一个路径）
        "$(dirname "$env_py")/modelscope" download "$repo" --include "$@" --local-dir "$dest" >&2
    fi
}

do_apply() {
    step "apply" "校验运行环境与三种引擎"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import httpx, transformers, yaml, mlx_lm" 2>/dev/null || { echo "错误：缺 httpx / transformers / pyyaml / mlx-lm" >&2; exit 1; }
    command -v llama-server >/dev/null || { echo "错误：缺 llama-server（brew install llama.cpp）" >&2; exit 1; }
    PYTHONPATH="$HANDSON_ROOT/engine" "$env_py" -c "import minivll.api_server" 2>/dev/null || { echo "错误：engine/minivll 不可导入" >&2; exit 1; }
    step "apply" "准备权重（ModelScope 主通道，已下载的跳过）"
    fetch mlx-community/GLM-4-9B-0414-4bit "$MODELS_DIR/mlx/GLM-4-9B-0414-4bit"
    fetch mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit "$MODELS_DIR/mlx/DeepSeek-R1-Distill-Qwen-1.5B-4bit"
    fetch mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit "$MODELS_DIR/mlx/DeepSeek-R1-Distill-Qwen-7B-4bit"
    fetch unsloth/Qwen3-0.6B-GGUF "$MODELS_DIR/gguf/Qwen3-0.6B-GGUF" \
        'Qwen3-0.6B-BF16.gguf' 'Qwen3-0.6B-Q8_0.gguf' 'Qwen3-0.6B-Q4_K_M.gguf'
    fetch unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF "$MODELS_DIR/gguf/DeepSeek-R1-Distill-Qwen-7B-GGUF" \
        'DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf'
}

do_observe() {
    step "observe" "跑兼容性矩阵：每格 加载 → 冒烟 → 一致性 → 答题 → 大海捞针 → 性能"
    echo "[看什么] 格子的结论分级；minivll 对非 Qwen3 架构应在加载阶段就报 UNSUPPORTED，而不是带病运行"
    mkdir -p "$TMP"
    local env_py
    env_py="$(llm_python)"
    PYTHONPATH="$QA:$HANDSON_ROOT/engine" "$env_py" -u compat_run.py configs/compat.yaml --tmp "$TMP" 2>&1 | { grep -v "^USDT" || true; }
    echo
    echo "完整数据卡: ${REPORT}"
}

do_clean() {
    step "clean" "清理 tmp/"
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

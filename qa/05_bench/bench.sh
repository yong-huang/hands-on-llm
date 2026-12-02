#!/usr/bin/env bash
# =============================================================================
# 05 · LLM 推理基准测试工具 —— TTFT / TPOT / ITL / 吞吐怎么测，以及怎么证明尺子是准的
#
# 被测服务是 mlx_lm.server + Qwen3-0.6B-4bit；指标口径与 vLLM 的 `vllm bench serve` 一致。
# 先用节拍固定的 mock 服务标定基准工具（测得的节拍必须等于设定值），再测真服务的
# ISL × OSL × 并发矩阵（18 组 × 20 请求，约 4 分钟），最后对照流式与非流式。
#
# 用法：./bench.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 llmlab venv、httpx / fastapi / uvicorn / transformers、0.6B 权重
#   observe 标定 → 预热 → 矩阵 → 对照 → 数据卡 results/stackqa_05_bench_card.md
#   clean   清 tmp/
# 标定不过（偏差 ≥ 5%）脚本直接非零退出：尺子不准，后面的数字没有意义。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA="$(cd .. && pwd)"
REPORT="$HANDSON_ROOT/results/stackqa_05_bench_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "校验运行环境（llmlab venv + 基准工具依赖）"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import httpx, fastapi, uvicorn, transformers, numpy, yaml, mlx_lm" 2>/dev/null || {
        echo "错误：缺 httpx / fastapi / uvicorn / transformers / pyyaml / mlx-lm" >&2; exit 1; }
    [[ -d "$MODELS_DIR/mlx/Qwen3-0.6B-4bit" && -d "$MODELS_DIR/Qwen3-0.6B" ]] || {
        echo "错误：需要 ~/models/mlx/Qwen3-0.6B-4bit（推理线实验 04）与 ~/models/Qwen3-0.6B（实验 02，取词表）" >&2; exit 1; }
    "$env_py" -c "import mlx.core as mx, torch; print(f'MLX {mx.__version__} | torch {torch.__version__} MPS 可用 {torch.backends.mps.is_available()}')"
}

do_observe() {
    step "observe" "mock 标定 → 真服务矩阵 → 流式/非流式对照"
    echo "[看什么] 标定段三个偏差都 < 5%；矩阵段 TTFT 随 ISL、TPOT 随并发的走向"
    mkdir -p "$TMP"
    local env_py rc
    env_py="$(llm_python)"
    set +e
    PYTHONPATH="$QA" "$env_py" bench_run.py configs/bench.yaml --tmp "$TMP" 2>&1 | { grep -v "^USDT" || true; }
    rc="${PIPESTATUS[0]}"
    set -e
    [[ "${rc}" -eq 0 ]] || { echo "基准未跑完（exit=${rc}）：标定没过或服务没起来" >&2; exit "${rc}"; }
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

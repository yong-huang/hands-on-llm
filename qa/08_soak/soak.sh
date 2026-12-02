#!/usr/bin/env bash
# =============================================================================
# 08 · 稳定性测试 —— 压测、长稳与故障注入：服务跑久了会不会漏、会不会慢、会不会坏
#
# 被测服务是 mlx_lm.server + Qwen3-0.6B-4bit。三段：
#   leak    mock 服务每请求留住 1 MB → 泄漏检测器（RSS 斜率 + R² 双条件）多快报警（对照：不泄漏）
#   faults  50 条畸形请求 / 超长输入 / 流式中途断开 / kill -9 后拉起
#   soak    长稳：并发波形 4 ↔ 16 交替，每 30 秒采样 RSS、句柄、热状态、TTFT/TPOT，每 10 分钟查输出质量
# 用法：./soak.sh [apply|leak|faults|smoke|soak|clean|all]
#   apply   校验环境
#   leak    只跑泄漏检出（约 3 分钟，不占 GPU）
#   faults  只跑故障注入（约 1 分钟）
#   smoke   3 分钟缩时长稳（验证流程；验收数字以 soak 为准）
#   soak    2 小时长稳（caffeinate 防休眠；期间不要在这台机器上跑别的 GPU 任务）
#   clean   清 tmp/
# 任一段的判据不满足 → 非零退出。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA="$(cd .. && pwd)"
REPORT="$HANDSON_ROOT/results/stackqa_08_soak_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }
run_part() {   # $1: --only 的取值   $2: 长稳时长（秒，可空）
    local env_py rc
    env_py="$(llm_python)"
    mkdir -p "$TMP"
    set +e
    if [[ -n "${2:-}" ]]; then      # 长稳挂机：caffeinate 防止机器休眠
        PYTHONPATH="$QA" caffeinate -i "$env_py" -u soak_run.py configs/soak.yaml --tmp "$TMP" --only "$1" --duration "$2" 2>&1 | { grep -v "^USDT" || true; }
    else
        PYTHONPATH="$QA" "$env_py" -u soak_run.py configs/soak.yaml --tmp "$TMP" --only "$1" 2>&1 | { grep -v "^USDT" || true; }
    fi
    rc="${PIPESTATUS[0]}"
    set -e
    [[ "${rc}" -eq 0 ]] || { echo "本段未通过（exit=${rc}）" >&2; exit "${rc}"; }
}

do_apply() {
    step "apply" "校验运行环境（llmlab venv）"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import httpx, fastapi, uvicorn, transformers, yaml, mlx_lm" 2>/dev/null || {
        echo "错误：缺 httpx / fastapi / uvicorn / transformers / pyyaml / mlx-lm" >&2; exit 1; }
    "$env_py" -c "import mlx.core as mx; print(f'MLX {mx.__version__}')"
    command -v caffeinate >/dev/null || { echo "错误：缺 caffeinate（macOS 自带）" >&2; exit 1; }
}

do_clean() {
    step "clean" "清理 tmp/"
    rm -rf "$TMP"
    echo "已清理 ${TMP}/（${REPORT} 保留）"
}

main() {
    local target="${1:-all}"
    case "${target}" in
        apply)  do_apply ;;
        leak)   do_apply; step "leak" "泄漏检出"; run_part leak ;;
        faults) do_apply; step "faults" "故障注入"; run_part faults ;;
        smoke)  do_apply; step "smoke" "3 分钟缩时长稳"; run_part soak 180 ;;
        soak)   do_apply; step "soak" "2 小时长稳（caffeinate 防休眠）"; run_part soak 7200 ;;
        clean)  do_clean ;;
        all)    do_apply; step "leak" "泄漏检出"; run_part leak; step "faults" "故障注入"; run_part faults
                step "soak" "2 小时长稳（caffeinate 防休眠）"; run_part soak 7200 ;;
        *) echo "可用: apply | leak | faults | smoke | soak | clean | all" >&2; exit 1 ;;
    esac
    echo
    echo "完整数据卡: ${REPORT}"
}

main "$@"

#!/usr/bin/env bash
# =============================================================================
# 06 · 性能回归判定与基准噪声治理 —— 下降多少算回归，机器有波动怎么办
#
# 判定器 framework/perf_gate.py：变化幅度（> max(floor, k × 基线 CV)）与置换检验显著性双条件。
# 本实验用节拍固定的 mock 服务量它的检出率与误报率，再用真服务量化三类噪声源
# （冷启动 / 后台 CPU 负载 / 热状态）各自的变异系数，最后写成《性能回归判定规范》。
#
# 用法：./perf_gate.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 llmlab venv 与依赖
#   observe 规则用例（快）→ mock 检出率/误报率用例（慢，约 1.5 分钟）→ 真服务噪声实验（约 3 分钟）→ 数据卡
#   clean   清 tmp/
# 检出率 < 9/10 或误报 > 1/20 → 非零退出。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA="$(cd .. && pwd)"
EXP="$(pwd)"
REPORT="$HANDSON_ROOT/results/stackqa_06_perf_gate_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }
run_pytest() {   # $1: -m 表达式   $2: 日志文件名   $3: 说明
    local env_py rc
    env_py="$(llm_python)"
    set +e
    (cd "$QA" && QA_PERF_GATE_JSON="$EXP/$TMP/perf_gate_mock.json" "$env_py" -m pytest tests/test_perf_gate.py -m "$1") \
        > "$EXP/$TMP/$2.log" 2>&1
    rc=$?
    set -e
    grep -E "passed|failed|error" "$EXP/$TMP/$2.log" | grep -v "^USDT" || true
    [[ "${rc}" -eq 0 ]] || { echo "用例失败（exit=${rc}）：$3，见 tmp/$2.log" >&2; exit "${rc}"; }
}

do_apply() {
    step "apply" "校验运行环境（llmlab venv）"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import httpx, fastapi, uvicorn, transformers, yaml, mlx_lm" 2>/dev/null || {
        echo "错误：缺 httpx / fastapi / uvicorn / transformers / pyyaml / mlx-lm" >&2; exit 1; }
    "$env_py" -c "import mlx.core as mx; print(f'MLX {mx.__version__}')"
}

do_observe() {
    mkdir -p "$TMP"
    rm -f "$TMP/perf_gate_mock.json"
    step "observe" "判定规则用例（合成序列，不依赖服务）"
    run_pytest "not slow" "pytest_rules" "规则用例"
    step "observe" "mock 服务：注入 10% / 20% 退化各判定 10 次，无退化 20 次"
    echo "[看什么] 检出 ≥ 9/10、误报 ≤ 1/20；统计结果写进 tmp/perf_gate_mock.json 供数据卡复用"
    run_pytest "slow" "pytest_slow" "mock 检出率用例"
    step "observe" "真服务噪声实验：冷启动 / 后台 CPU 负载 / 热状态"
    local env_py rc
    env_py="$(llm_python)"
    set +e
    PYTHONPATH="$QA" "$env_py" -u perf_gate_run.py configs/perf_gate.yaml --tmp "$TMP" 2>&1 | { grep -v "^USDT" || true; }
    rc="${PIPESTATUS[0]}"
    set -e
    [[ "${rc}" -eq 0 ]] || { echo "判定器未达标（exit=${rc}）" >&2; exit "${rc}"; }
    echo
    echo "完整数据卡: ${REPORT}；判定规范: regression_spec.md"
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

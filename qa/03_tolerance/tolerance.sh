#!/usr/bin/env bash
# =============================================================================
# 03 · 容差标定 —— 用误差分布给每个（算子, 实现, dtype）定容差，不再拍脑袋
#
# 项目 02 的容差是按 dtype 给的经验值；本实验给每个组合采 200 组随机输入，
# 对「每组最大误差」取对数正态上界再乘安全系数，写回 framework/tolerance.yaml，
# 然后用两重交叉验证证明它可用：新鲜采样误报为 0；项目 02 的 426 条用例（含 4 个变异体）照旧全绿。
#
# 用法：./tolerance.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 llmlab venv 与 pytest 系列
#   observe 标定（约 1 分钟）→ 新鲜采样交叉验证 → 跑全量用例（428 条）→ 数据卡 results/stackqa_03_tolerance_card.md
#   clean   清 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA="$(cd .. && pwd)"
REPORT="$HANDSON_ROOT/results/stackqa_03_tolerance_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "校验运行环境（llmlab venv + pytest 系列）"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import pytest, yaml, mlx.core, torch" 2>/dev/null || {
        echo "错误：缺 pytest / pyyaml / mlx / torch，先跑 ../02_ops_verify/ops_verify.sh apply" >&2; exit 1; }
    "$env_py" -c "import mlx.core as mx, torch; print(f'MLX {mx.__version__} 默认设备 {mx.default_device()} | torch {torch.__version__} MPS 可用 {torch.backends.mps.is_available()}')"
}

do_observe() {
    mkdir -p "$TMP"
    local env_py rc
    env_py="$(llm_python)"
    step "observe" "标定：每个（算子, 实现, dtype）采 200 组随机输入，取对数正态上界 × 安全系数"
    echo "[看什么] 每行的「实测最大」与上界的差距；同名 dtype 不同实现的 atol 可以差几个数量级"
    set +e
    PYTHONPATH="$QA" "$env_py" calibrate.py configs/tolerance_calib.yaml --tmp "$TMP" 2>&1 | { grep -v "^USDT" || true; }
    rc="${PIPESTATUS[0]}"
    set -e
    [[ "${rc}" -eq 0 ]] || { echo "标定未通过（新鲜采样出现误报，exit=${rc}）" >&2; exit "${rc}"; }

    step "observe" "交叉验证：用新容差跑全量用例（项目 02 的 426 条 + 2 条容差自检）"
    set +e
    # 只跑实验 02 与本实验的四个测试文件：qa/tests 是全线共用的，后续实验的用例由它们自己的脚本跑
    QA_RESULTS_JSON="$PWD/$TMP/ops_results.json" "$env_py" -m pytest \
        "$QA/tests/test_ops.py" "$QA/tests/test_mutants.py" "$QA/tests/test_shared_kernel.py" "$QA/tests/test_tolerance.py" \
        --junitxml="$TMP/junit.xml" > "$TMP/pytest.log" 2>&1
    rc=$?
    set -e
    grep -E "passed|failed|FAILED" "$TMP/pytest.log" | grep -v "^USDT" || true
    [[ "${rc}" -eq 0 ]] || { echo "项目 02 矩阵有用例失败（exit=${rc}），见 ${TMP}/pytest.log" >&2; exit "${rc}"; }

    step "observe" "数据卡要点"
    sed -n '/^## 五/,$p' "$REPORT"
    echo "完整数据卡: ${REPORT}"
}

do_clean() {
    step "clean" "清理 tmp/"
    rm -rf "$TMP"
    echo "已清理 ${TMP}/（${REPORT} 与 framework/tolerance.yaml 保留）"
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

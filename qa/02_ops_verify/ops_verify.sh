#!/usr/bin/env bash
# =============================================================================
# 02 · 算子正确性验证框架（L0）—— 对标 CPU fp64 参考的参数化矩阵 + 变异测试
#
# 被测对象是 Mac 替身栈里的「算子库」：MLX 内置算子、torch MPS 算子、手写 Metal kernel
# （冒充厂商自研算子，缺陷就植在它身上）。参考实现一律 torch CPU fp64。
#
# 用法：./ops_verify.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 llmlab venv，缺 pytest / xdist / hypothesis / pyyaml 就补装
#   observe 跑 qa/tests 全量矩阵（426 条，约 2 秒）→ 渲染数据卡 results/stackqa_02_ops_card.md
#   clean   清 tmp/（比对账本、JUnit XML）
# 任一用例失败脚本非零退出；账本与 JUnit 落在 tmp/，供数据卡与后续实验的 CI / 门禁读取。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA="$(cd .. && pwd)"
REPORT="$HANDSON_ROOT/results/stackqa_02_ops_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "校验运行环境（llmlab venv + pytest 系列）"
    local env_py
    env_py="$(ensure_llmlab_env)"
    if ! "$env_py" -c "import pytest, yaml, mlx.core, torch" 2>/dev/null; then
        echo "补装 pytest / pytest-xdist / hypothesis / pyyaml（清华源）"
        "$env_py" -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple pytest pytest-xdist hypothesis pyyaml
    fi
    "$env_py" - <<'PY'
import platform, pytest, yaml
import mlx.core as mx, torch
print(f"Python {platform.python_version()} | pytest {pytest.__version__} | MLX {mx.__version__} 默认设备 {mx.default_device()} | "
      f"torch {torch.__version__} MPS 可用 {torch.backends.mps.is_available()}")
PY
}

do_observe() {
    step "observe" "跑算子矩阵：算子 × 实现 × dtype × 输入用例，全部对标 CPU fp64"
    echo "[看什么] 结尾的 passed 数；变异体用例（test_mutant_detected）证明框架抓得到植入的缺陷"
    mkdir -p "$TMP"
    local env_py rc
    env_py="$(llm_python)"
    # QA_RESULTS_JSON：conftest 在 session 结束时把比对账本落盘，供数据卡渲染。
    # 输出先落日志再回显：set -e / pipefail 下用管道会吞掉 pytest 的退出码，这里要拿它决定脚本成败
    set +e
    # 不再传 -q：pytest.ini 的 addopts 已有一个，叠成 -qq 会把「N passed」汇总行吞掉
    # 只跑本实验的三个测试文件：qa/tests 是全线共用的，后续实验的用例由它们自己的脚本跑
    QA_RESULTS_JSON="$PWD/$TMP/ops_results.json" "$env_py" -m pytest \
        "$QA/tests/test_ops.py" "$QA/tests/test_mutants.py" "$QA/tests/test_shared_kernel.py" \
        --junitxml="$TMP/junit.xml" > "$TMP/pytest.log" 2>&1
    rc=$?
    set -e
    grep -v "^USDT" "$TMP/pytest.log" || true
    if [[ -f "$TMP/ops_results.json" ]]; then
        step "observe" "渲染数据卡"
        "$env_py" ops_card.py --results "$TMP/ops_results.json" --junit "$TMP/junit.xml" --out "$REPORT" 2>&1 | { grep -v "^USDT" || true; }
        sed -n '/^## 二/,/^## 三/p' "$REPORT" | sed '$d'
        echo "完整数据卡: $REPORT"
    else
        echo "账本没生成（用例收集阶段就失败了），见 $TMP/pytest.log" >&2
    fi
    # macOS 自带 bash 3.2 会把紧跟变量名的全角标点吞进变量名：变量一律写 ${rc}
    [[ "${rc}" -eq 0 ]] || { echo "有用例失败（exit=${rc}），见上方 FAILED 行与 ${TMP}/junit.xml" >&2; exit "${rc}"; }
}

do_clean() {
    step "clean" "清理 tmp/"
    rm -rf "$TMP"
    echo "已清理 $TMP/（$REPORT 保留：它是对照组证据）"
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

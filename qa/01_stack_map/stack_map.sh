#!/usr/bin/env bash
# =============================================================================
# 01 · 替身芯片栈地形图 —— 没有目标芯片，把 Mac 上的现成件逐层当替身探一遍
#
# 芯片公司真机上的 Driver / Runtime / 编译器 / 算子库 / 推理引擎，在这台 Mac 上
# 分别由 IOKit / MLX runtime / mx.compile / MLX 与 MPS 算子 / mlx_lm.server 顶替。
# 本实验自上而下探查六层（外加单 GPU 上的"互联层"），每层至少一条断言。
#
# 用法：./stack_map.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 llmlab venv、MLX / torch MPS 与 0.6B 小杯权重（全线的运行前置）
#   observe 六层探查共 24 条断言，任一失败非零退出；报告落盘 results/stackqa_01_stack_map.md
#   clean   清 tmp/（服务日志、计算图导出、JSON 摘要），并兜底收掉残留的服务进程
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/stackqa_01_stack_map.md"
MODEL_DIR="$MODELS_DIR/mlx/Qwen3-0.6B-4bit"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "校验运行环境（复用全系列共用的 llmlab venv）"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import mlx.core, torch, yaml, mlx_lm" 2>/dev/null || {
        echo "错误：缺 mlx / torch / pyyaml / mlx-lm" >&2; exit 1; }
    "$env_py" - <<'PY'
import mlx.core as mx, torch
print(f"MLX {mx.__version__} 默认设备 {mx.default_device()} | torch {torch.__version__} MPS 可用 {torch.backends.mps.is_available()}")
PY
    [[ -d "$MODEL_DIR" ]] || { echo "错误：缺少权重目录 ${MODEL_DIR}（inference 线实验 04 的 perf_baseline.sh 会自动下载）" >&2; exit 1; }
    echo "权重就位: $MODEL_DIR"
}

do_observe() {
    step "observe" "六层探查：引擎 → 编译器 → 算子 → Runtime → 互联 → Driver"
    echo "[看什么] 每层至少一条 ✅；算子层里 MLX fp32 matmul 的误差反常是本实验最重要的发现"
    mkdir -p "$TMP"
    local env_py
    env_py="$(llm_python)"
    # 输出先落日志再回显：set -e / pipefail 下用管道会吞掉探针的退出码，这里要拿它决定脚本成败
    set +e
    "$env_py" stack_probe.py configs/stack_map.yaml --out "$REPORT" --tmp "$TMP" > "$TMP/probe.log" 2>&1
    local rc=$?
    set -e
    grep -v "^USDT" "$TMP/probe.log" || true
    step "observe" "报告要点"
    sed -n '/^## 三/,/^## 四/p' "$REPORT" | sed '$d'
    echo "完整报告: $REPORT"
    # macOS 自带 bash 3.2 会把紧跟变量名的全角标点吞进变量名：变量一律写 ${rc}
    [[ "${rc}" -eq 0 ]] || { echo "有断言失败（exit=${rc}），见上方 ❌ 行" >&2; exit "${rc}"; }
}

do_clean() {
    step "clean" "清理 tmp/，兜底收掉残留的服务进程"
    # 探查脚本用 finally 收进程；被 Ctrl-C 打断时才会残留，按 pid 文件收
    if [[ -f "$TMP/mlx_server.pid" ]]; then
        local pid
        pid="$(cat "$TMP/mlx_server.pid")"
        if ps -p "$pid" -o command= 2>/dev/null | grep -q "mlx_lm server"; then
            kill "$pid" && echo "已收掉残留的 mlx_lm.server（pid ${pid}）"
        fi
    fi
    rm -rf "$TMP"
    echo "已清理 $TMP/（$REPORT 保留：它是后续实验的对照组证据）"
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

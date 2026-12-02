#!/usr/bin/env bash
# =============================================================================
# 07 · 性能剖析 —— 慢，慢在哪一行？用 trace 证据说话
#
# 植入 4 个典型性能缺陷（多余的同步 / 每步重建计算图 / GPU→CPU 往返 / 按头循环的注意力），
# 每个缺陷：计时 3 遍（提速倍数）→ torch.profiler 采 Chrome Trace → 自写分析器给出热点表、
# 空闲间隙、同步次数（定位证据）→ Perfetto trace_processor 用 SQL 对同一份 trace 交叉验证
# （Top3 算子一致且误差 < 1% 才算数）。最后给基线的请求耗时拆解（prefill / decode / 采样 / 框架开销）。
#
# 用法：./profiler.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 llmlab venv、torch MPS、trace_processor_shell 可执行
#   observe 4 缺陷 × (计时 + trace + 交叉验证) + 拆解 → results/stackqa_07_profiler_card.md
#   clean   清 tmp/
# 交叉验证不一致或提速 ≥1.5× 的缺陷不足 3 个 → 非零退出。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA="$(cd .. && pwd)"
REPORT="$HANDSON_ROOT/results/stackqa_07_profiler_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "校验运行环境（llmlab venv + torch MPS + Perfetto trace_processor）"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import torch, yaml; assert torch.backends.mps.is_available(), 'MPS 不可用'" 2>/dev/null || {
        echo "错误：缺 torch 或 MPS 不可用" >&2; exit 1; }
    local shell_path
    shell_path="$("$env_py" -c "import yaml, pathlib; print(pathlib.Path(yaml.safe_load(open('configs/profiler.yaml'))['perfetto']['trace_processor_shell']).expanduser())")"
    [[ -x "$shell_path" ]] || { echo "错误：trace_processor_shell 不可执行：$shell_path（见实验 07 的 README 安装段）" >&2; exit 1; }
    echo "trace_processor：$shell_path"
}

do_observe() {
    step "observe" "4 缺陷计时 + trace 证据 + Perfetto 交叉验证 + 耗时拆解"
    echo "[看什么] 交叉验证要 Top3 一致且 <1%；空闲间隙只该在 extra_sync 缺陷里暴涨"
    mkdir -p "$TMP"
    local env_py rc
    env_py="$(llm_python)"
    set +e
    PYTHONPATH="$QA" "$env_py" profile_run.py configs/profiler.yaml --tmp "$TMP" 2>&1 | { grep -v "^USDT" || true; }
    rc="${PIPESTATUS[0]}"
    set -e
    [[ "${rc}" -eq 0 ]] || { echo "剖析未完成或验证未过（exit=${rc}）" >&2; exit "${rc}"; }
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
        *)       echo "用法：$0 [apply|observe|clean|all]" >&2; exit 2 ;;
    esac
}

main "$@"

#!/usr/bin/env bash
# =============================================================================
# 20 · 可观测基线（日志 / 回放 / 指标 / 追踪）
#
# 用法：./observability.sh [apply|observe|clean|all]   （默认 all）
#   apply   起 mock + 可观测网关 → 四断言 → 报告落盘
#   observe usage.jsonl 样例 + /metrics 输出
#   clean   删除验收报告与 keys.db/ledger.db/usage.jsonl
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_20_observability_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③④：日志 / 回放 / 指标 / 追踪"
    "$(llm_python)" observability_lab.py --out "$REPORT" | tail -9
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "日志样例 + /metrics"
    local env_py
    env_py=$(llm_python)
    "$env_py" -m minigw.mock_provider --port 18090 > /tmp/minigw_20_mock.log 2>&1 &
    local mock_pid=$!
    "$env_py" -m minigw.proxy --port 8000 --registry ../05_mock_and_baseline/configs/models.yaml \
        --keys-db keys.db --ledger-db ledger.db --usage-log usage.jsonl \
        --tokenizer-dir ~/models/mlx/Qwen3-4B-Instruct-2507-4bit \
        > /tmp/minigw_20.log 2>&1 &
    local gw_pid=$!
    trap 'kill ${gw_pid:-} ${mock_pid:-} 2>/dev/null || true' EXIT
    sleep 3
    curl -s -o /dev/null http://127.0.0.1:8000/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"mock-model","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}'
    echo "--- usage.jsonl 末行 ---"; tail -1 usage.jsonl
    echo "--- /metrics 节选 ---"; curl -s http://127.0.0.1:8000/metrics | head -4
}

do_clean() {
    step "clean" "删除验收报告与数据文件"
    rm -f "$REPORT" keys.db ledger.db usage.jsonl
    echo "已删除 $(basename "$REPORT") 与 keys.db/ledger.db/usage.jsonl"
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

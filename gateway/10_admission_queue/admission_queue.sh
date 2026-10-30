#!/usr/bin/env bash
# =============================================================================
# 10 · 并发控制与优先级排队
#
# 用法：./admission_queue.sh [apply|observe|clean|all]   （默认 all）
#   apply   起 mock + 准入网关 → 四断言 → 报告落盘
#   observe x-priority 头现场演示（low 排队时 high 插队）
#   clean   删除验收报告
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_10_admission_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③④：并发上限 / 插队 / 背压 / aging"
    "$(llm_python)" admission_lab.py --out "$REPORT" | tail -9
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "x-priority 现场演示：low 占满后 high 插队"
    local env_py
    env_py=$(llm_python)
    "$env_py" -m minigw.mock_provider --port 18090 > /tmp/minigw_10_mock.log 2>&1 &
    local mock_pid=$!
    "$env_py" -m minigw.proxy --port 8000 --registry configs/models.yaml \
        --concurrency 2 --queue-mode queue > /tmp/minigw_10.log 2>&1 &
    local gw_pid=$!
    trap 'kill ${gw_pid:-} ${mock_pid:-} 2>/dev/null || true' EXIT
    sleep 3
    curl -s http://127.0.0.1:18090/config -d '{"latency_ms": 800}' >/dev/null
    echo "--- 4 个 low 后台先发，1 个 high 再发（看路由日志 queued_s/priority）---"
    for _ in $(seq 1 4); do
        curl -s -o /dev/null -H 'x-priority: low' http://127.0.0.1:8000/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{"model":"queued","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}' &
    done
    sleep 0.1
    curl -s -o /dev/null -H 'x-priority: high' http://127.0.0.1:8000/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"queued","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}'
    wait
    grep -E '"priority"' /tmp/minigw_10.log | tail -5
}

do_clean() {
    step "clean" "删除验收报告"
    rm -f "$REPORT"
    echo "已删除 $(basename "$REPORT")"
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

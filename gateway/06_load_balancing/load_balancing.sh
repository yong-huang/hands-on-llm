#!/usr/bin/env bash
# =============================================================================
# 06 · 负载均衡策略（RR / 加权 / EWMA / 最少在途）
#
# 用法：./load_balancing.sh [apply|observe|clean|all]   （默认 all）
#   apply   起三 mock + 注册表网关 → 四策略分布断言 → 报告落盘
#   observe 热切换演示：同一条 curl 换 x-lb-strategy 头，看路由日志分布
#   clean   删除验收报告
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_06_lb_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③④：RR / 加权 / EWMA / 最少在途"
    "$(llm_python)" lb_lab.py --out "$REPORT" | tail -10
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "热切换演示：同一请求换 x-lb-strategy 头"
    local env_py
    env_py=$(llm_python)
    for port in 18090 18091 18092; do
        "$env_py" -m minigw.mock_provider --port "$port" > /tmp/minigw_06_mock$port.log 2>&1 &
    done
    local gw_pid=$!
    "$env_py" -m minigw.proxy --port 8000 --registry configs/models.yaml \
        > /tmp/minigw_06.log 2>&1 &
    gw_pid=$!
    trap 'kill ${gw_pid:-} 2>/dev/null || true; for p in 18090 18091 18092; do lsof -tiTCP:$p -sTCP:LISTEN 2>/dev/null | xargs kill 2>/dev/null || true; done' EXIT
    sleep 3
    for strategy in round_robin weighted least_inflight; do
        echo "--- x-lb-strategy: $strategy（连发 6 次的 deployment 分布）---"
        for _ in $(seq 1 6); do
            curl -s -m 10 http://127.0.0.1:8000/v1/chat/completions \
                -H "Content-Type: application/json" \
                -H "x-lb-strategy: $strategy" \
                -d '{"model":"qwen-4b","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}' \
                -o /dev/null
        done
        grep '"deployment"' /tmp/minigw_06.log | tail -6 \
            | grep -o '"deployment": "[^"]*"' | sort | uniq -c
    done
    kill "$gw_pid" 2>/dev/null || true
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

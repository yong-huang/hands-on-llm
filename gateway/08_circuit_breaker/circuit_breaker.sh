#!/usr/bin/env bash
# =============================================================================
# 08 · 熔断与健康检查（三态熔断器 + 主动探活）
#
# 用法：./circuit_breaker.sh [apply|observe|clean|all]   （默认 all）
#   apply   起 mock + 独立 llama-server(:18095) + 熔断/探活网关 → 四断言 → 报告落盘
#   observe 熔断三态的现场演示（/internal/breaker 状态机随请求迁移）
#   clean   删除验收报告
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_08_breaker_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③④：三态机 / 快速失败 / 单探测 / 主动探活（含 kill 实测）"
    "$(llm_python)" breaker_lab.py --out "$REPORT" | tail -10
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "熔断三态现场：错误率拉满看 /internal/breaker 迁移"
    local env_py
    env_py=$(llm_python)
    "$env_py" -m minigw.mock_provider --port 18090 > /tmp/minigw_08_mock.log 2>&1 &
    local mock_pid=$!
    "$env_py" -m minigw.proxy --port 8000 --registry configs/models.yaml \
        --breaker --breaker-window 10 --breaker-threshold 0.5 \
        --breaker-open-seconds 3 --health-interval 0 > /tmp/minigw_08.log 2>&1 &
    local gw_pid=$!
    trap 'kill ${gw_pid:-} ${mock_pid:-} 2>/dev/null || true' EXIT
    sleep 3
    curl -s http://127.0.0.1:18090/config -d '{"error_rate": 1.0}' >/dev/null
    echo "--- 连打 10 个（窗口 10 全失败 → open）---"
    for _ in $(seq 1 10); do
        curl -s -o /dev/null -w "%{http_code} " http://127.0.0.1:8000/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{"model":"cb503","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}'
    done; echo
    "$env_py" -c "
import json, urllib.request
print('breaker:', json.load(urllib.request.urlopen('http://127.0.0.1:8000/internal/breaker')))"
    echo "--- open 期间再来一发（快速失败 503）---"
    curl -s -m 5 -w " (%{time_total}s)\n" -o /dev/null \
        http://127.0.0.1:8000/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"cb503","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}'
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

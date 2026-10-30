#!/usr/bin/env bash
# =============================================================================
# 07 · 超时、重试与回退链
#
# 用法：./retry_fallback.sh [apply|observe|clean|all]   （默认 all）
#   apply   起双 mock + 韧性网关(max_attempts=3) → 四断言 → 报告落盘
#   observe 手动演示：切 fail_first_n 看重试节奏，切全故障看回退
#   clean   删除验收报告
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_07_retry_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③④：重试 / Retry-After / 幂等边界 / 回退链"
    "$(llm_python)" retry_lab.py --out "$REPORT" | tail -10
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "韧性网关现场：fail_first_n=2 的重试节奏（curl 可见总耗时）"
    local env_py
    env_py=$(llm_python)
    "$env_py" -m minigw.mock_provider --port 18093 > /tmp/minigw_07_mock.log 2>&1 &
    local a_pid=$!
    "$env_py" -m minigw.mock_provider --port 18094 > /tmp/minigw_07_mockb.log 2>&1 &
    local b_pid=$!
    "$env_py" -m minigw.proxy --port 8000 --registry configs/models.yaml \
        --max-attempts 3 --retry-base-ms 100 > /tmp/minigw_07.log 2>&1 &
    local gw_pid=$!
    trap 'kill ${gw_pid:-} ${a_pid:-} ${b_pid:-} 2>/dev/null || true' EXIT
    sleep 3
    curl -s http://127.0.0.1:18093/config -d '{"fail_first_n": 2, "fail_status": 503}' >/dev/null
    echo "--- retry503（前 2 次 503，第 3 次成功）---"
    curl -s -m 30 -w "http=%{http_code} total=%{time_total}s\n" \
        http://127.0.0.1:8000/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"retry503","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}' | head -2
    curl -s http://127.0.0.1:18093/config -d '{"fail_first_n": 99, "fail_status": 503}' >/dev/null
    echo "--- failover（a 全故障 → 回退 b，看 x-fallback-from 头）---"
    curl -s -m 30 -D - -o /dev/null http://127.0.0.1:8000/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -H 'x-lb-strategy: least_inflight' \
        -d '{"model":"failover","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}' \
        | grep -iE "^HTTP|x-fallback-from"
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

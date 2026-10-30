#!/usr/bin/env bash
# =============================================================================
# 09 · 限流（RPM/TPM 双维令牌桶）
#
# 用法：./rate_limiting.sh [apply|observe|clean|all]   （默认 all）
#   apply   起 mock + 限流网关 → 四断言 → 报告落盘
#   observe CLI 造带配额的 key + 429 现场演示（含 Retry-After 头）
#   clean   删除验收报告与 keys.db
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_09_ratelimit_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③④：RPM / TPM / key 隔离 / 配额边界"
    "$(llm_python)" rate_limit_lab.py --out "$REPORT" | tail -10
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "CLI 造配额 key + 429 现场"
    local env_py
    env_py=$(llm_python)
    rm -f keys.db
    local k1 k2
    k1=$("$env_py" -m minigw.cli --db keys.db create --name demo5rpm --models "*" --rpm 5)
    "$env_py" -m minigw.mock_provider --port 18090 > /tmp/minigw_09_mock.log 2>&1 &
    local mock_pid=$!
    "$env_py" -m minigw.proxy --port 8000 --registry ../05_mock_and_baseline/configs/models.yaml \
        --keys-db keys.db --rate-limit > /tmp/minigw_09.log 2>&1 &
    local gw_pid=$!
    trap 'kill ${gw_pid:-} ${mock_pid:-} 2>/dev/null || true' EXIT
    sleep 3
    echo "--- 5 RPM 的 key 连打 7 发（第 6 发起 429）---"
    for _ in $(seq 1 7); do
        curl -s -o /dev/null -w "%{http_code} " http://127.0.0.1:8000/v1/chat/completions \
            -H "Authorization: Bearer $k1" -H 'Content-Type: application/json' \
            -d '{"model":"mock-model","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}'
    done; echo
    echo "--- 第 8 发看 429 信封与 Retry-After 头 ---"
    curl -s -D - -m 5 http://127.0.0.1:8000/v1/chat/completions \
        -H "Authorization: Bearer $k1" -H 'Content-Type: application/json' \
        -d '{"model":"mock-model","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}' \
        | grep -iE "^HTTP|retry-after|rate_limit"
}

do_clean() {
    step "clean" "删除验收报告与 keys.db"
    rm -f "$REPORT" keys.db
    echo "已删除 $(basename "$REPORT") 与 keys.db"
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

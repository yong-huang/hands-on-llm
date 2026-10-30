#!/usr/bin/env bash
# =============================================================================
# 14 · 精确缓存
#
# 用法：./exact_cache.sh [apply|observe|clean|all]   （默认 all）
#   apply   起 mock + 缓存网关 → 五断言 → 报告落盘
#   observe /internal/cache 命中统计现场
#   clean   删除验收报告与 keys.db
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_14_cache_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③④⑤：hit/miss / 非确定性 / TTL / 重复消除 / 伪流式"
    "$(llm_python)" exact_cache_lab.py --out "$REPORT" | tail -10
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "缓存命中统计现场"
    local env_py
    env_py=$(llm_python)
    "$env_py" -m minigw.mock_provider --port 18090 > /tmp/minigw_14_mock.log 2>&1 &
    local mock_pid=$!
    "$env_py" -m minigw.proxy --port 8000 --registry ../05_mock_and_baseline/configs/models.yaml \
        --cache-exact --cache-ttl 60 > /tmp/minigw_14.log 2>&1 &
    local gw_pid=$!
    trap 'kill ${gw_pid:-} ${mock_pid:-} 2>/dev/null || true' EXIT
    sleep 3
    echo "--- 同一请求连打 3 次，看 /internal/cache 计数 ---"
    for _ in $(seq 1 3); do
        curl -s -o /dev/null http://127.0.0.1:8000/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{"model":"mock-model","temperature":0,"max_tokens":8,"messages":[{"role":"user","content":"你好"}]}'
    done
    curl -s http://127.0.0.1:8000/internal/cache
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

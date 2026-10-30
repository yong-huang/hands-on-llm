#!/usr/bin/env bash
# =============================================================================
# 11 · ⛓️ 金丝雀发布与混沌演练（第二阶段集成点）
#
# 用法：./canary_chaos.sh [apply|observe|clean|all]   （默认 all）
#   apply   起双 mock + 金丝雀网关 → 三断言（粘性/影子/混沌自动暂停）→ 报告落盘
#   observe 金丝雀状态机现场：/internal/canary 随故障注入自动暂停
#   clean   删除验收报告与 keys.db
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_11_canary_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③：粘性分流 / 影子模式 / 混沌自动暂停（含 k6）"
    "$(llm_python)" canary_lab.py --out "$REPORT" | tail -8
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "金丝雀状态机现场：50% 放量 → v2 错误率拉满 → 自动暂停"
    local env_py
    env_py=$(llm_python)
    "$env_py" -m minigw.mock_provider --port 18090 > /tmp/minigw_11_mock1.log 2>&1 &
    local m1=$!
    "$env_py" -m minigw.mock_provider --port 18091 > /tmp/minigw_11_mock2.log 2>&1 &
    local m2=$!
    "$env_py" -m minigw.proxy --port 8000 --registry configs/models.yaml \
        > /tmp/minigw_11.log 2>&1 &
    local gw_pid=$!
    trap 'kill ${gw_pid:-} ${m1:-} ${m2:-} 2>/dev/null || true' EXIT
    sleep 3
    curl -s http://127.0.0.1:8000/internal/canary -d '{"model":"canary-demo","stable":"can-v1","canary":"can-v2","weight":50,"mode":"canary"}' >/dev/null
    curl -s http://127.0.0.1:18091/config -d '{"error_rate": 0.8}' >/dev/null
    echo "--- 30 个请求打过去（50% 分流，v2 错误率 80%）---"
    for _ in $(seq 1 30); do
        curl -s -o /dev/null http://127.0.0.1:8000/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{"model":"canary-demo","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}'
    done
    "$env_py" -c "
import json, urllib.request
snap = json.load(urllib.request.urlopen('http://127.0.0.1:8000/internal/canary'))['canary-demo']
print('paused:', snap['paused'], '| reason:', snap['paused_reason'][:60])
print('canary error rate:', snap['canary_error_rate'])"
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

#!/usr/bin/env bash
# =============================================================================
# 13 · 成本计价与预算
#
# 用法：./cost_budget.sh [apply|observe|clean|all]   （默认 all）
#   apply   起 mock + 计价网关 → 四断言 → 报告落盘
#   observe x-cost / x-budget-remaining 头现场演示
#   clean   删除验收报告与 keys.db/ledger.db
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_13_cost_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③④：计价对账 / 预算硬停 / 日窗口隔离 / 未知模型 0 价"
    "$(llm_python)" cost_budget_lab.py --out "$REPORT" | tail -9
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "x-cost 头现场：单请求的即时成本与预算余量"
    local env_py
    env_py=$(llm_python)
    rm -f keys.db
    "$env_py" -m minigw.mock_provider --port 18090 > /tmp/minigw_13_mock.log 2>&1 &
    local mock_pid=$!
    "$env_py" -m minigw.cli --db keys.db create --name demo --models "*" \
        --budget 0.0001 > /tmp/k13.txt
    local k
    k=$(cat /tmp/k13.txt)
    "$env_py" -m minigw.proxy --port 8000 --registry ../03_model_registry/configs/models.yaml \
        --keys-db keys.db --ledger-db ledger.db --prices-yaml configs/prices.yaml \
        > /tmp/minigw_13.log 2>&1 &
    local gw_pid=$!
    trap 'kill ${gw_pid:-} ${mock_pid:-} 2>/dev/null || true' EXIT
    sleep 3
    echo "--- 3 个请求的 x-cost 与 x-budget-remaining ---"
    for _ in $(seq 1 3); do
        curl -s -D - -o /dev/null http://127.0.0.1:8000/v1/chat/completions \
            -H "Authorization: Bearer $k" -H 'Content-Type: application/json' \
            -d '{"model":"mock-model","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}' \
            | grep -iE "^x-cost|^x-budget" | tr '\n' ' '; echo
    done
}

do_clean() {
    step "clean" "删除验收报告与 keys.db/ledger.db"
    rm -f "$REPORT" keys.db ledger.db
    echo "已删除 $(basename "$REPORT") 与 keys.db/ledger.db"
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

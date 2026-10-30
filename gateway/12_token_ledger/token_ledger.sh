#!/usr/bin/env bash
# =============================================================================
# 12 · Token 计数与用量账本
#
# 用法：./token_ledger.sh [apply|observe|clean|all]   （默认 all）
#   apply   起 mock + 账本网关 → 四断言 → 报告落盘
#   observe /internal/ledger 对账视图 + 账本行样例
#   clean   删除验收报告与 ledger.db
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_12_ledger_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③④：预估精度 / 账本对账 / 上下文守卫 / 钳制"
    "$(llm_python)" token_ledger_lab.py --out "$REPORT" | tail -9
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "账本对账视图（SQL 汇总 = /internal/ledger）"
    local env_py
    env_py=$(llm_python)
    "$env_py" -m minigw.mock_provider --port 18090 > /tmp/minigw_12_mock.log 2>&1 &
    local mock_pid=$!
    "$env_py" -m minigw.proxy --port 8000 --registry configs/models.yaml \
        --ledger-db ledger.db --tokenizer-dir ~/models/mlx/Qwen3-4B-Instruct-2507-4bit \
        --max-ctx 1024 > /tmp/minigw_12.log 2>&1 &
    local gw_pid=$!
    trap 'kill ${gw_pid:-} ${mock_pid:-} 2>/dev/null || true' EXIT
    sleep 3
    for i in 1 2 3; do
        curl -s -o /dev/null http://127.0.0.1:8000/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d "{\"model\":\"ledger-mock\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"对账样本 $i\"}]}"
    done
    "$env_py" -c "
import json, sqlite3, urllib.request
s = json.load(urllib.request.urlopen('http://127.0.0.1:8000/internal/ledger'))
print('internal/ledger:', s)
conn = sqlite3.connect('ledger.db')
print('SQL 求和:', conn.execute('SELECT COUNT(*), SUM(total_tokens) FROM ledger').fetchone())
for row in conn.execute('SELECT request_id, est_prompt_tokens, prompt_tokens, completion_tokens FROM ledger LIMIT 3'):
    print('row:', row)"
}

do_clean() {
    step "clean" "删除验收报告与 ledger.db"
    rm -f "$REPORT" ledger.db
    echo "已删除 $(basename "$REPORT") 与 ledger.db"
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

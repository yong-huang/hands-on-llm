#!/usr/bin/env bash
# =============================================================================
# 23 · Admin API 与配置热更新
#
# 用法：./admin_hotreload.sh [apply|observe|clean|all]   （默认 all）
#   apply   起 mock + admin 网关 → 四断言 → 报告落盘
#   observe admin API 现场（key CRUD + reload + 状态）
#   clean   删除验收报告与 keys.db/ledger.db
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_23_admin_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③④：key CRUD / 热更新 / 压测重载 / 坏配置"
    "$(llm_python)" admin_lab.py --out "$REPORT" | tail -9
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "Admin API 现场"
    local env_py
    env_py=$(llm_python)
    "$env_py" -m minigw.mock_provider --port 18090 > /tmp/minigw_23_mock.log 2>&1 &
    local mock_pid=$!
    "$env_py" -m minigw.proxy --port 8000 --registry ../05_mock_and_baseline/configs/models.yaml \
        --keys-db keys.db --templates-yaml ../18_prompt_template/configs/templates.yaml \
        --admin-token demo-admin > /tmp/minigw_23.log 2>&1 &
    local gw_pid=$!
    trap 'kill ${gw_pid:-} ${mock_pid:-} 2>/dev/null || true' EXIT
    sleep 3
    echo "--- 创建 key ---"
    curl -s -X POST http://127.0.0.1:8000/admin/keys \
        -H 'x-admin-token: demo-admin' -H 'Content-Type: application/json' \
        -d '{"name":"demo","models":["*"],"rpm":10}' | head -c 80; echo
    echo "--- 列出 keys ---"
    curl -s http://127.0.0.1:8000/admin/keys \
        -H 'x-admin-token: demo-admin' | head -c 200; echo
    echo "--- reload ---"
    curl -s -X POST http://127.0.0.1:8000/admin/reload \
        -H 'x-admin-token: demo-admin'; echo
    echo "--- 无 token → 401 ---"
    curl -s -o /dev/null -w "%{http_code}\n" -X POST http://127.0.0.1:8000/admin/keys \
        -H 'Content-Type: application/json' -d '{"name":"x"}'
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

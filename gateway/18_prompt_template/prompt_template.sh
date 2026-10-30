#!/usr/bin/env bash
# =============================================================================
# 18 · 提示词模板与装饰
#
# 用法：./prompt_template.sh [apply|observe|clean|all]   （默认 all）
#   apply   起 mock + 模板网关 → 四断言 → 报告落盘
#   observe x-prompt-template 头现场（v1/v2 切换 + 缺变量 400）
#   clean   删除验收报告与 keys.db
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_18_template_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③④：渲染一致性 / 版本切换 / 错误码 / 生命周期"
    "$(llm_python)" prompt_template_lab.py --out "$REPORT" | tail -8
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "x-prompt-template 现场演示"
    local env_py
    env_py=$(llm_python)
    "$env_py" -m minigw.mock_provider --port 18090 > /tmp/minigw_18_mock.log 2>&1 &
    local mock_pid=$!
    "$env_py" -m minigw.proxy --port 8000 --registry ../05_mock_and_baseline/configs/models.yaml \
        --templates-yaml configs/templates.yaml > /tmp/minigw_18.log 2>&1 &
    local gw_pid=$!
    trap 'kill ${gw_pid:-} ${mock_pid:-} 2>/dev/null || true' EXIT
    sleep 3
    echo "--- v1 模板 ---"
    curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/v1/chat/completions \
        -H 'x-prompt-template: safety-v1' -H 'Content-Type: application/json' \
        -d '{"model":"mock-model","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}'
    echo "--- v2 带 team 变量 ---"
    curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/v1/chat/completions \
        -H 'x-prompt-template: safety-v2' -H 'x-template-vars: team=infra' \
        -H 'Content-Type: application/json' \
        -d '{"model":"mock-model","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}'
    echo "--- v2 缺变量（400 missing_variable）---"
    curl -s http://127.0.0.1:8000/v1/chat/completions \
        -H 'x-prompt-template: safety-v2' -H 'Content-Type: application/json' \
        -d '{"model":"mock-model","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}' | head -c 150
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

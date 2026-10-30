#!/usr/bin/env bash
# =============================================================================
# 16 · PII 脱敏与还原
#
# 用法：./pii_guard.sh [apply|observe|clean|all]   （默认 all）
#   apply   起 mock + PII 网关 → 四断言 → 报告落盘
#   observe 脱敏/还原现场（含 PII 的请求打过去，看 mock 收到的脱敏文本）
#   clean   删除验收报告与 keys.db
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_16_pii_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③④：检出 / 脱敏透传 / 响应还原 / 误检控制"
    "$(llm_python)" pii_lab.py --out "$REPORT" | tail -9
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "脱敏现场：含 PII 的请求 → mock 收到的（脱敏后）文本"
    local env_py
    env_py=$(llm_python)
    "$env_py" -m minigw.mock_provider --port 18090 > /tmp/minigw_16_mock.log 2>&1 &
    local mock_pid=$!
    "$env_py" -m minigw.proxy --port 8000 --registry ../05_mock_and_baseline/configs/models.yaml \
        --pii-guard > /tmp/minigw_16.log 2>&1 &
    local gw_pid=$!
    trap 'kill ${gw_pid:-} ${mock_pid:-} 2>/dev/null || true' EXIT
    sleep 3
    echo "--- 客户端发送：手机号+邮箱+身份证 ---"
    curl -s http://127.0.0.1:8000/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"mock-model","max_tokens":8,"messages":[{"role":"user","content":"我的手机 13812345678，邮箱 alice@example.com，身份证 110101199003077578"}]}' \
        | head -c 200
    echo; echo "--- 上游视角（脱敏器单元演示）---"
    "$env_py" -c "
import sys; sys.path.insert(0, '$HANDSON_ROOT/gateway')
from minigw.guard_pii import PIISanitizer
san = PIISanitizer()
text = '我的手机 13812345678，邮箱 alice@example.com，身份证 110101199003077578'
cleaned, mp = san.sanitize(text)
print('脱敏后:', cleaned)
print('映射:', json.dumps(mp, ensure_ascii=False))
print('还原:', san.restore(cleaned, mp))" 2>/dev/null || \
    PYTHONPATH=$HANDSON_ROOT/gateway "$env_py" -c "
import json
from minigw.guard_pii import PIISanitizer
san = PIISanitizer()
text = '我的手机 13812345678，邮箱 alice@example.com，身份证 110101199003077578'
cleaned, mp = san.sanitize(text)
print('脱敏后:', cleaned)
print('映射:', json.dumps(mp, ensure_ascii=False))
print('还原:', san.restore(cleaned, mp))"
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

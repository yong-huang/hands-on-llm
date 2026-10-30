#!/usr/bin/env bash
# =============================================================================
# 19 · 流式安全的响应变换
#
# 用法：./stream_transform.sh [apply|observe|clean|all]   （默认 all）
#   apply   起 mock + 变换网关 → 五断言 → 报告落盘
#   observe think 剥离现场（x-keep-think 对照）
#   clean   删除验收报告与 keys.db
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_19_transform_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③④⑤：1000 次剥离 / 端到端 / JSON 重试 / 透传 / 延迟"
    "$(llm_python)" stream_transform_lab.py --out "$REPORT" | tail -10
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "think 剥离现场（x-keep-think 对照）"
    local env_py
    env_py=$(llm_python)
    "$env_py" /tmp/minigw_19_mock.py > /dev/null 2>&1 || true
    PYTHONPATH=/tmp "$env_py" -m uvicorn minigw_19_mock:app --port 18090 \
        --log-level warning > /tmp/minigw_19_mock.log 2>&1 &
    local mock_pid=$!
    "$env_py" -m minigw.proxy --port 8000 --registry ../05_mock_and_baseline/configs/models.yaml \
        --transform > /tmp/minigw_19.log 2>&1 &
    local gw_pid=$!
    trap 'kill ${gw_pid:-} ${mock_pid:-} 2>/dev/null || true' EXIT
    sleep 3
    echo "--- 默认（剥离）---"
    curl -s http://127.0.0.1:8000/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"mock-model","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}' \
        | "$env_py" -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'][:60])"
    echo "--- x-keep-think: 1（透传）---"
    curl -s http://127.0.0.1:8000/v1/chat/completions \
        -H 'x-keep-think: 1' -H 'Content-Type: application/json' \
        -d '{"model":"mock-model","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}' \
        | "$env_py" -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'][:60])"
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

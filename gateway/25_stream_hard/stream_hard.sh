#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh
REPORT="$HANDSON_ROOT/results/gateway_25_stream_hard_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"
step() { echo; echo "=====> [$1] $2"; }
do_apply() {
    step "apply" "验收 ①②③④"
    "$(llm_python)" stream_hard_lab.py --out "$REPORT" | tail -8
    echo "验收报告: $REPORT"
}
do_observe() {
    step "observe" "慢流现场"
    "$(llm_python)" -m minigw.mock_provider --port 18090 > /dev/null 2>&1 &
    local mock_pid=$!
    sleep 2
    curl -s http://127.0.0.1:18090/config -d '{"slow_stream_interval_ms": 2000}' > /dev/null
    curl -sN -m 15 http://127.0.0.1:18090/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"mock-model","stream":true,"messages":[{"role":"user","content":"hi"}]}' | head -8
    kill $mock_pid 2>/dev/null
}
do_clean() { rm -f "$REPORT"; echo "done"; }
main() {
    local target="${1:-all}"; case "$target" in
        apply) do_apply ;; observe) do_observe ;; clean) do_clean ;; all) do_apply; do_observe ;;
        *) echo "可用: apply|observe|clean|all" >&2; exit 1 ;; esac
}
main "$@"

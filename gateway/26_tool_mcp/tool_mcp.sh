#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh
REPORT="$HANDSON_ROOT/results/gateway_26_tool_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"
do_apply() { "$(llm_python)" tool_mcp_lab.py --out "$REPORT" | tail -6; echo "验收报告: $REPORT"; }
do_clean() { rm -f "$REPORT" keys.db; }
main() { case "${1:-all}" in apply) do_apply ;; clean) do_clean ;; all) do_apply ;; *) exit 1 ;; esac }
main "$@"

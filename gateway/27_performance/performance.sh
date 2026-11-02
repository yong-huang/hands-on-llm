#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh
REPORT="$HANDSON_ROOT/results/gateway_27_perf_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"
do_apply() { "$(llm_python)" perf_lab.py --out "$REPORT" | tail -5; echo "验收报告: $REPORT"; }
do_clean() { rm -f "$REPORT" keys.db; }
main() { case "${1:-all}" in apply) do_apply ;; clean) do_clean ;; all) do_apply ;; *) exit 1 ;; esac }
main "$@"

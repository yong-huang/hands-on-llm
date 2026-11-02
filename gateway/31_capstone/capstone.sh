#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh
REPORT="$HANDSON_ROOT/results/gateway_31_capstone_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"
do_apply() { "$(llm_python)" capstone_lab.py --out "$REPORT" | tail -5; echo "card: $REPORT"; }
do_clean() { rm -f "$REPORT" keys.db ledger.db; }
main() { case "${1:-all}" in apply) do_apply ;; clean) do_clean ;; all) do_apply ;; *) exit 1 ;; esac }
main "$@"

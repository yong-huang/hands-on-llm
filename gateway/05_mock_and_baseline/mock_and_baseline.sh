#!/usr/bin/env bash
# =============================================================================
# 05 · ⛓️ 故障注入 mock 供应商 + 网关基线卡（第一阶段集成点）
#
# 用法：./mock_and_baseline.sh [apply|observe|clean|all]   （默认 all）
#   apply   起 mock(:18090) → 注册表(+mock)鉴权网关(:8000) → 验收①②③ → 基线卡落盘
#   observe 七种故障模式的现场演示（延迟/429/慢流/断流各来一发）
#   clean   删除基线卡与 keys.db
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_05_baseline_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③：故障矩阵 / 注册表收编 / 基线卡"
    "$(llm_python)" baseline_lab.py --out "$REPORT" | tail -16
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "现场演示：起 mock + 网关，切四种故障各打一发"
    local env_py
    env_py=$(llm_python)
    "$env_py" -m minigw.mock_provider --port 18090 > /tmp/minigw_05_mock.log 2>&1 &
    local mock_pid=$!
    trap 'kill ${mock_pid:-} ${gw_pid:-} 2>/dev/null || true' EXIT
    for _ in $(seq 1 15); do
        curl -fsS -m 2 http://127.0.0.1:18090/health >/dev/null 2>&1 && break
        sleep 1
    done
    "$env_py" -m minigw.proxy --port 8000 --registry configs/models.yaml \
        > /tmp/minigw_05.log 2>&1 &
    gw_pid=$!
    for _ in $(seq 1 15); do
        curl -fsS -m 2 http://127.0.0.1:8000/health >/dev/null 2>&1 && break
        sleep 1
    done

    local demo
    for demo in latency_ms:400 status_code:418 slow_stream_interval_ms:300 trunc_stream:1; do
        echo "--- 故障 $demo ---"
        curl -s http://127.0.0.1:18090/config -d "{\"${demo%%:*}\": ${demo##*:}}" >/dev/null
        if [[ "$demo" == slow_stream* || "$demo" == trunc* ]]; then
            curl -sN -m 10 http://127.0.0.1:18090/v1/chat/completions \
                -H 'Content-Type: application/json' \
                -d '{"model":"mock-model","stream":true,"messages":[{"role":"user","content":"hi"}]}' \
                2>/dev/null | head -6 || true
        else
            curl -s -m 10 -w " (http=%{http_code}, %{time_total}s)\n" \
                http://127.0.0.1:18090/v1/chat/completions \
                -H 'Content-Type: application/json' \
                -d '{"model":"mock-model","messages":[{"role":"user","content":"hi"}]}' | head -2
        fi
    done
    curl -s http://127.0.0.1:18090/reset >/dev/null
}

do_clean() {
    step "clean" "删除基线卡与 keys.db"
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

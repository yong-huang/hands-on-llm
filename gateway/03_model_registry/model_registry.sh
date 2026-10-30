#!/usr/bin/env bash
# =============================================================================
# 03 · 模型注册表与虚拟模型
#
# 用法：./model_registry.sh [apply|observe|clean|all]   （默认 all）
#   apply   起三供应商+0.6B 小杯 → 注册表模式拉起网关(:8000) → 验收①②③④ → 报告落盘 → 网关退出
#   observe 起供应商 + 注册表网关，/v1/models 与 qwen-mini / qwen-4b 各打一条
#   clean   删除验收报告
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

GW_PORT=8000
REGISTRY="configs/models.yaml"
REPORT="$HANDSON_ROOT/results/gateway_03_registry_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

free_port() {
    local port pids p cmd
    for port in "$GW_PORT"; do
        pids=$(lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null || true)
        for p in $pids; do
            cmd=$(ps -p "$p" -o command= 2>/dev/null || true)
            case "$cmd" in
                *minigw.proxy*) echo "       清理残留网关 pid=${p}（:${port}）"; kill "$p" 2>/dev/null || true ;;
                *) echo "端口 ${port} 被其他程序占用（pid=${p}: ${cmd}），请手动处理" >&2; exit 1 ;;
            esac
        done
    done
    sleep 1
}

wait_health() {
    local port="$1" i
    for i in $(seq 1 30); do
        curl -fsS -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && return 0
        sleep 1
    done
    return 1
}

do_apply() {
    step "apply" "三供应商 + 0.6B 小杯就位（providers.sh start，幂等）"
    (cd ../02_providers_translate && ./providers.sh start all)

    free_port
    local env_py gw_pid
    env_py=$(llm_python)

    step "apply" "后台拉起注册表模式网关（:${GW_PORT} ← ${REGISTRY}）"
    "$env_py" -m minigw.proxy --port "$GW_PORT" --registry "$REGISTRY" \
        > /tmp/minigw_03.log 2>&1 &
    gw_pid=$!
    trap 'kill "${gw_pid:-}" 2>/dev/null || true' EXIT

    step "apply" "等待 /health 就绪"
    wait_health "$GW_PORT" || { echo "网关未就绪，日志："; tail -20 /tmp/minigw_03.log; exit 1; }

    step "apply" "验收 ①②③④：聚合 / 准入 / 虚拟模型路由 / 坏配置拒绝"
    "$env_py" registry_lab.py --gateway "http://127.0.0.1:$GW_PORT" \
        --log /tmp/minigw_03.log --registry "$REGISTRY" --out "$REPORT" | tail -12

    step "apply" "网关退出（trap 兜底）"
    kill "$gw_pid" 2>/dev/null || true
    wait "$gw_pid" 2>/dev/null || true
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "供应商 + 注册表网关（:${GW_PORT}）"
    (cd ../02_providers_translate && ./providers.sh start all)
    free_port
    local env_py gw_pid
    env_py=$(llm_python)
    "$env_py" -m minigw.proxy --port "$GW_PORT" --registry "$REGISTRY" \
        > /tmp/minigw_03.log 2>&1 &
    gw_pid=$!
    trap 'kill "${gw_pid:-}" 2>/dev/null || true' EXIT
    wait_health "$GW_PORT" || { echo "网关未就绪"; exit 1; }

    step "observe" "GET /v1/models：聚合清单（虚拟模型名，不泄露部署与内部路径）"
    curl -s "http://127.0.0.1:$GW_PORT/v1/models" | "$env_py" -m json.tool

    step "observe" "qwen-mini（0.6B 小杯）与 qwen-4b 各打一条"
    local model
    for model in qwen-mini qwen-4b; do
        echo "--- model=$model ---"
        curl -s -m 300 "http://127.0.0.1:$GW_PORT/v1/chat/completions" \
            -H "Content-Type: application/json" \
            -d "{\"model\":\"$model\",\"temperature\":0,\"max_tokens\":24,\"messages\":[{\"role\":\"user\",\"content\":\"数到三\"}]}" \
            | "$env_py" -c "import sys,json; d=json.load(sys.stdin); c=d['choices'][0]; print('finish:', c['finish_reason'], '| content:', repr(c['message']['content'][:30]))"
    done
    echo "--- 路由日志（末 2 行：deployment 字段记录选择结果）---"
    tail -2 /tmp/minigw_03.log || true

    kill "$gw_pid" 2>/dev/null || true
    wait "$gw_pid" 2>/dev/null || true
}

do_clean() {
    step "clean" "删除验收报告"
    rm -f "$REPORT"
    echo "已删除 $(basename "$REPORT")；minigw/registry.py 是网关模块，不删"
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

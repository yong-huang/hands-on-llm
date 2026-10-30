#!/usr/bin/env bash
# =============================================================================
# 02 · 三供应商起立与协议翻译
#
# 用法：./providers_translate.sh [apply|observe|clean|all]   （默认 all）
#   apply   起三供应商（providers.sh start）→ 起主网关(:8000)与故障网关(:8002)
#           → 验收 ①②③④（lab 脚本）→ 报告落盘 → 网关退出
#   observe 起三供应商 + 主网关，同一 prompt 打三家，看三种上游翻译后的统一回答
#   clean   删除验收报告（供应商服务器用 ./providers.sh stop 单独管理）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

GW_PORT=8000
GW_BAD_PORT=8002
REPORT="$HANDSON_ROOT/results/gateway_02_providers_card.md"
MLX_MODEL="$MODELS_DIR/mlx/Qwen3-4B-Instruct-2507-4bit"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

free_port() {  # 清掉自己的残留网关（主/故障两个端口），他者占用报错退出
    local port pids p cmd
    for port in "$GW_PORT" "$GW_BAD_PORT"; do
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

wait_health() {  # $1=端口；用 curl -fsS 退出码判断（grep -q 管道有 SIGPIPE 坑）
    local port="$1" i
    for i in $(seq 1 30); do
        curl -fsS -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && return 0
        sleep 1
    done
    return 1
}

start_gateway() {  # $1=端口 $2=日志  其余参数透传给 minigw.proxy
    local port="$1" log="$2"; shift 2
    local env_py; env_py=$(llm_python)
    "$env_py" -m minigw.proxy --port "$port" "$@" > "$log" 2>&1 &
    echo $!
}

do_apply() {
    step "apply" "三供应商就位（providers.sh start，幂等）"
    ./providers.sh start all

    free_port
    local env_py gw_pid gw_bad_pid
    env_py=$(llm_python)

    step "apply" "后台拉起主网关（:${GW_PORT}，三条路由）"
    gw_pid=$(start_gateway "$GW_PORT" /tmp/minigw_02.log \
        --ollama-url http://127.0.0.1:11434 \
        --llamacpp-url http://127.0.0.1:8081 \
        --mlx-url http://127.0.0.1:8082 --mlx-model "$MLX_MODEL")
    trap 'kill ${gw_pid:-} ${gw_bad_pid:-} 2>/dev/null || true' EXIT

    step "apply" "后台拉起故障网关（:${GW_BAD_PORT}，llamacpp→死端口 8999、mlx→半截流 fixture :8091）"
    gw_bad_pid=$(start_gateway "$GW_BAD_PORT" /tmp/minigw_02_bad.log \
        --ollama-url http://127.0.0.1:11434 \
        --llamacpp-url http://127.0.0.1:8999 \
        --mlx-url http://127.0.0.1:8091 --mlx-model "$MLX_MODEL")

    step "apply" "等待两个网关 /health 就绪"
    wait_health "$GW_PORT" || { echo "主网关未就绪，日志："; tail -20 /tmp/minigw_02.log; exit 1; }
    wait_health "$GW_BAD_PORT" || { echo "故障网关未就绪，日志："; tail -20 /tmp/minigw_02_bad.log; exit 1; }

    step "apply" "验收 ①②③④：统一 schema / finish 对齐 / 三故障归一化 / 流式一致性"
    "$env_py" providers_translate_lab.py \
        --gateway "http://127.0.0.1:$GW_PORT" \
        --gateway-bad "http://127.0.0.1:$GW_BAD_PORT" \
        --out "$REPORT" | tail -22

    step "apply" "网关退出（trap 兜底；供应商服务器由 providers.sh 管理）"
    kill "$gw_pid" "$gw_bad_pid" 2>/dev/null || true
    wait "$gw_pid" 2>/dev/null || true
    wait "$gw_bad_pid" 2>/dev/null || true
    echo "验收报告: $REPORT"
    echo "（供应商仍在运行；./providers.sh stop all 可停）"
}

do_observe() {
    step "observe" "三供应商就位 + 主网关（:${GW_PORT}）"
    ./providers.sh start all
    free_port
    local env_py gw_pid
    env_py=$(llm_python)
    gw_pid=$(start_gateway "$GW_PORT" /tmp/minigw_02.log \
        --ollama-url http://127.0.0.1:11434 \
        --llamacpp-url http://127.0.0.1:8081 \
        --mlx-url http://127.0.0.1:8082 --mlx-model "$MLX_MODEL")
    trap 'kill ${gw_pid:-} 2>/dev/null || true' EXIT
    wait_health "$GW_PORT" || { echo "网关未就绪"; exit 1; }

    step "observe" "同一 prompt 打三家：看三条路由翻译后的统一回答"
    local model
    for model in qwen3:4b qwen3-4b-gguf qwen3-4b-mlx; do
        echo "--- model=$model ---"
        curl -s -m 300 "http://127.0.0.1:$GW_PORT/v1/chat/completions" \
            -H "Content-Type: application/json" \
            -d "{\"model\":\"$model\",\"temperature\":0,\"max_tokens\":600,\"messages\":[{\"role\":\"user\",\"content\":\"用一句话解释什么是限流。\"}]}" \
            | "$env_py" -c "
import json, sys
d = json.load(sys.stdin)
m = d['choices'][0]['message']
ans = m.get('content') or ''
if not ans.strip():
    ans = '（思考节选）' + (m.get('reasoning') or '')[:50] + '……'
print(f\"finish={d['choices'][0]['finish_reason']} usage={d.get('usage', {}).get('completion_tokens', '?')}tok\")
print('回答:', ans[:80])
"
    done

    kill "$gw_pid" 2>/dev/null || true
    wait "$gw_pid" 2>/dev/null || true
}

do_clean() {
    step "clean" "删除验收报告"
    rm -f "$REPORT"
    echo "已删除 $(basename "$REPORT")；minigw/providers/ 是网关模块，不删；供应商服务器 ./providers.sh stop all"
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

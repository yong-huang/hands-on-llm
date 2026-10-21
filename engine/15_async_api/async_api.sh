#!/usr/bin/env bash
# =============================================================================
# 15 · ⛓️ AsyncEngine 与 OpenAI API 服务 —— 第三阶段收官：能被 OpenAI SDK 调用
#
# 用法：./async_api.sh [apply|observe|clean|all]   （默认 all）
#   apply   后台拉起 api_server → 4 路并发流式 / SSE 裸协议 / 流式拼接一致性
#           / 并发收益 → 报告落盘 → 服务退出
#   observe 复用已运行服务（需先手动起：见 How It Works）跑客户端断言
#   clean   删除报告
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

MODEL_REPO="Qwen/Qwen3-0.6B"
PORT=8321
REPORT="$HANDSON_ROOT/results/engine_15_api_card.md"
export PYTHONPATH="$HANDSON_ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

free_port() {
    # 残留的旧代码服务占着端口时，新服务会绑定失败、请求全打到旧实现
    # （10-21 踩坑：health 打到旧进程照样 ok，验收全 ❌）——只清自己的，他者占用报错退出
    local pids p cmd
    pids=$(lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)
    [ -z "$pids" ] && return 0
    for p in $pids; do
        cmd=$(ps -p "$p" -o command= 2>/dev/null || true)
        case "$cmd" in
            *minivll.api_server*)
                echo "       清理残留服务 pid=$p（旧实现进程）"
                kill "$p" 2>/dev/null || true ;;
            *) echo "端口 $PORT 被其他程序占用（pid=$p: $cmd），请手动处理" >&2; exit 1 ;;
        esac
    done
    sleep 1
}

do_apply() {
    step "apply" "确保 $MODEL_REPO 就位"
    local model_dir env_py
    model_dir=$(ensure_modelscope_model "$MODEL_REPO")
    env_py=$(llm_python)
    free_port

    step "apply" "后台拉起 api_server（:8321）"
    "$env_py" -m minivll.api_server --model "$model_dir" --port "$PORT" \
        > /tmp/minivll_server.log 2>&1 &
    SRV_PID=$!
    echo "$SRV_PID" > /tmp/minivll_server.pid
    trap 'kill "$SRV_PID" 2>/dev/null || true' EXIT

    step "apply" "等待 /health 就绪"
    for _ in $(seq 1 60); do
        if curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q ok; then
            break
        fi
        sleep 2
    done
    curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q ok || {
        echo "服务未就绪，日志："; tail -20 /tmp/minivll_server.log; exit 1; }

    step "apply" "端到端验收：SDK 并发流式 / SSE 裸协议 / 拼接一致性 / 并发收益"
    "$env_py" async_api_lab.py --base-url "http://127.0.0.1:$PORT" --out "$REPORT" | tail -6

    step "apply" "服务退出（trap 兜底）"
    kill "$SRV_PID" 2>/dev/null || true
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "拉起服务 + 快速冒烟（非流式 1 条）"
    local model_dir env_py
    model_dir="$MODELS_DIR/${MODEL_REPO##*/}"
    env_py=$(llm_python)
    free_port
    "$env_py" -m minivll.api_server --model "$model_dir" --port "$PORT" \
        > /tmp/minivll_server.log 2>&1 &
    SRV_PID=$!
    trap 'kill "$SRV_PID" 2>/dev/null || true' EXIT
    for _ in $(seq 1 60); do
        curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q ok && break
        sleep 2
    done
    curl -s -m 120 "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":32}' \
        | "$env_py" -c "import json,sys; print('回答:', json.load(sys.stdin)['choices'][0]['message']['content'])"
    kill "$SRV_PID" 2>/dev/null || true
}

do_clean() {
    step "clean" "删除报告"
    rm -f "$REPORT"
    echo "已删除 $(basename "$REPORT")；minivll/{async_engine,api_server}.py 是引擎模块，不删"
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

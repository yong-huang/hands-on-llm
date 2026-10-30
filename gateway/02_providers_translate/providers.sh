#!/usr/bin/env bash
# =============================================================================
# 02 · 三供应商一键起停（providers.sh）
#
# 用法：./providers.sh [start|stop|status|restart] [all|ollama|llamacpp|mlx]
#   （默认 start all；ollama 是常驻应用，这里只做就绪检查，不代启）
#
#   llamacpp  llama-server 加载 GGUF Qwen3-4B-Instruct-2507 Q4_K_M，:8081
#   mlx       mlx_lm.server 加载 MLX Qwen3-4B-Instruct-2507-4bit，:8082
#   ollama    检查 :11434 与 qwen3:4b 就绪（用户自己的 ollama 应用负责启停）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

LP=8081
MP=8082
MP_MINI=8083
GGUF="$MODELS_DIR/gguf/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
MLXDIR="$MODELS_DIR/mlx/Qwen3-4B-Instruct-2507-4bit"
MLXDIR_MINI="$MODELS_DIR/mlx/Qwen3-0.6B-4bit"
PID_LL="/tmp/minigw_llamacpp.pid"
PID_MLX="/tmp/minigw_mlx.pid"
PID_MLX_MINI="/tmp/minigw_mlx_mini.pid"

step() { echo "=====> $1"; }

up_llamacpp() { curl -sf -m 2 "http://127.0.0.1:$LP/health" >/dev/null 2>&1; }
up_mlx()      { curl -sf -m 2 "http://127.0.0.1:$MP/v1/models" >/dev/null 2>&1; }
up_mlx_mini() { curl -sf -m 2 "http://127.0.0.1:$MP_MINI/v1/models" >/dev/null 2>&1; }
up_ollama()   { curl -sf -m 2 "http://127.0.0.1:11434/api/version" >/dev/null 2>&1; }

start_llamacpp() {
    if up_llamacpp; then echo "llamacpp :$LP 已在跑（复用）"; return 0; fi
    [[ -f "$GGUF" ]] || { echo "缺少 GGUF 权重：$GGUF" >&2; exit 1; }
    step "启动 llama-server（Q4_K_M → :${LP}）"
    nohup llama-server -m "$GGUF" --host 127.0.0.1 --port "$LP" \
        -c 4096 -np 2 --cache-reuse 256 \
        > /tmp/minigw_llamacpp.log 2>&1 &
    echo $! > "$PID_LL"
    local i
    for i in $(seq 1 90); do
        up_llamacpp && break
        [[ $i -eq 90 ]] && { echo "llama-server 180s 未就绪，日志尾部：" >&2; tail -15 /tmp/minigw_llamacpp.log >&2; exit 1; }
        sleep 2
    done
    echo "llamacpp :$LP 就绪（pid $(cat "$PID_LL")，等待 $((i*2))s）"
}

start_mlx() {
    if up_mlx; then echo "mlx :$MP 已在跑（复用）"; return 0; fi
    [[ -d "$MLXDIR" ]] || { echo "缺少 MLX 权重目录：$MLXDIR" >&2; exit 1; }
    step "启动 mlx_lm.server（4bit → :${MP}）"
    nohup "$(llm_python)" -m mlx_lm server --model "$MLXDIR" \
        --host 127.0.0.1 --port "$MP" \
        > /tmp/minigw_mlx.log 2>&1 &
    echo $! > "$PID_MLX"
    local i
    for i in $(seq 1 90); do
        up_mlx && break
        [[ $i -eq 90 ]] && { echo "mlx 180s 未就绪，日志尾部：" >&2; tail -15 /tmp/minigw_mlx.log >&2; exit 1; }
        sleep 2
    done
    echo "mlx :$MP 就绪（pid $(cat "$PID_MLX")，等待 $((i*2))s）"
}

# 0.6B 小杯：mlx_lm.server 一次只装一个模型，虚拟模型 qwen-mini 需要独立实例
start_mlx_mini() {
    if up_mlx_mini; then echo "mlx-mini :$MP_MINI 已在跑（复用）"; return 0; fi
    [[ -d "$MLXDIR_MINI" ]] || { echo "缺少 MLX 权重目录：$MLXDIR_MINI" >&2; exit 1; }
    step "启动 mlx_lm.server mini（0.6B → :${MP_MINI}）"
    nohup "$(llm_python)" -m mlx_lm server --model "$MLXDIR_MINI" \
        --host 127.0.0.1 --port "$MP_MINI" \
        > /tmp/minigw_mlx_mini.log 2>&1 &
    echo $! > "$PID_MLX_MINI"
    local i
    for i in $(seq 1 60); do
        up_mlx_mini && break
        [[ $i -eq 60 ]] && { echo "mlx-mini 120s 未就绪，日志尾部：" >&2; tail -15 /tmp/minigw_mlx_mini.log >&2; exit 1; }
        sleep 2
    done
    echo "mlx-mini :$MP_MINI 就绪（pid $(cat "$PID_MLX_MINI")，等待 $((i*2))s）"
}

check_ollama() {
    if ! up_ollama; then
        echo "ollama 未运行：先启动 ollama（菜单栏应用或 \`ollama serve\`）" >&2
        exit 1
    fi
    if ! ollama show qwen3:4b >/dev/null 2>&1; then
        echo "ollama 缺少模型 qwen3:4b：\`ollama pull qwen3:4b\` 后重试" >&2
        exit 1
    fi
    echo "ollama :11434 就绪（qwen3:4b）"
}

stop_one() {  # $1=名字 $2=pid文件 $3=健康检查函数名
    local p
    if [[ -f "$2" ]]; then
        p=$(cat "$2")
        kill "$p" 2>/dev/null || true
        rm -f "$2"
        echo "$1 已停止（pid ${p}）"
        return 0
    fi
    # 无 pid 文件（上次手动起的孤儿进程）：按端口找自己的进程清掉
    local port
    case "$1" in llamacpp) port=$LP ;; mlx-mini) port=$MP_MINI ;; *) port=$MP ;; esac
    for p in $(lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null || true); do
        local cmd; cmd=$(ps -p "$p" -o command= 2>/dev/null || true)
        case "$cmd" in
            *llama-server*|*mlx_lm*) kill "$p" 2>/dev/null || true; echo "$1 清理孤儿进程 pid=$p" ;;
            *) echo "端口 $port 被 $cmd 占用，未动" ;;
        esac
    done
}

do_status() {
    up_ollama   && echo "ollama   :11434  ✅" || echo "ollama   :11434  ❌（未运行）"
    up_llamacpp && echo "llamacpp :$LP  ✅" || echo "llamacpp :$LP  ❌"
    up_mlx      && echo "mlx      :$MP  ✅" || echo "mlx      :$MP  ❌"
    up_mlx_mini && echo "mlx-mini :$MP_MINI  ✅" || echo "mlx-mini :$MP_MINI  ❌"
}

main() {
    local action="${1:-start}" target="${2:-all}"
    case "$action" in
        status)  do_status; return 0 ;;
        stop)
            [[ "$target" == all || "$target" == llamacpp ]] && stop_one llamacpp "$PID_LL"
            [[ "$target" == all || "$target" == mlx ]] && stop_one mlx "$PID_MLX"
            [[ "$target" == all || "$target" == mlx ]] && stop_one mlx-mini "$PID_MLX_MINI"
            [[ "$target" == all || "$target" == ollama ]] && echo "ollama 由你的 ollama 应用管理，不代停"
            return 0 ;;
        restart) "$0" stop "$target"; "$0" start "$target"; return 0 ;;
        start) ;;
        *) echo "可用: start | stop | status | restart ×  all | ollama | llamacpp | mlx" >&2; exit 1 ;;
    esac
    # start
    [[ "$target" == all || "$target" == ollama ]] && check_ollama
    [[ "$target" == all || "$target" == llamacpp ]] && start_llamacpp
    [[ "$target" == all || "$target" == mlx ]] && start_mlx
    [[ "$target" == all || "$target" == mlx ]] && start_mlx_mini
    do_status
}

main "$@"

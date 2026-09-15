#!/usr/bin/env bash
# =============================================================================
# 08 · MLX server 与双框架对比 —— 同一套实验打两个 OpenAI 兼容服务
#
# 用法：./mlx_server.sh [apply|observe|clean|all]   （默认 all）
#   apply   确保 MLX 4bit（实验 02）与 GGUF Q4_K_M（实验 05）就绪
#   observe MLX server：cache 实验 + 并发实验 → llama-server：同两实验 → 对比卡
#   clean   杀残留进程 + 清 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

conf() { python3 -c "
import sys, os, yaml
d = yaml.safe_load(open('configs/serving.yaml'))
for k in sys.argv[1].split('.'): d = d[k]
print(os.path.expanduser(d) if isinstance(d, str) else d)
" "$1"; }

wait_health() { # $1=port $2=最长等待秒
    local i
    for i in $(seq 1 "$2"); do
        curl -sf "http://127.0.0.1:$1/health" >/dev/null 2>&1 \
            || curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null 2>&1 && return 0
        sleep 1
    done
    return 1
}

cleanup_servers() {
    # 兜底清理：无论中途怎么死，都不许把 server 留成孤儿
    local pf
    for pf in "$TMP/mlx.pid" "$TMP/llama.pid"; do
        if [[ -f "$pf" ]]; then
            kill "$(cat "$pf")" 2>/dev/null || true
            rm -f "$pf"
        fi
    done
    pkill -f "mlx_lm server.*$(conf mlx_server.port)" 2>/dev/null || true
    pkill -f "llama-server.*$(conf llama_server.port)" 2>/dev/null || true
}

run_mlx() {
    local port; port=$(conf mlx_server.port)
    # 端口预检：被不明进程占着就如实失败，绝不对着别人的服务做实验
    if curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
        echo "错误：端口 $port 已有服务在跑（可能是上次失败的孤儿）。" >&2
        echo "先清理：pkill -f 'mlx_lm server' 或换 configs/serving.yaml 里的端口" >&2
        return 1
    fi
    step "serve" "启动 mlx_lm.server（社区 4bit，:${port}）"
    nohup ~/venvs/llmlab/bin/python -m mlx_lm server \
        --model "$(conf mlx_server.model_dir)" \
        --host "$(conf mlx_server.host)" --port "$port" \
        > "$TMP/mlx_server.log" 2>&1 &
    echo $! > "$TMP/mlx.pid"
    if ! wait_health "$port" 120; then
        echo "错误：mlx server 120s 未就绪，日志尾部：" >&2; tail -15 "$TMP/mlx_server.log" >&2
        return 1
    fi
    echo "mlx server 就绪（pid $(cat "$TMP/mlx.pid")）"

    echo "--- cache 实验 ---"
    ~/venvs/llmlab/bin/python demo_cache_hit.py "http://127.0.0.1:$port" configs/serving.yaml \
        "$(conf mlx_server.model_dir)" | tee "$TMP/mlx_cache.txt" || echo "cache 实验失败（记录现象，不中断对比）"
    echo "--- 并发实验 ---"
    # conf 读的是相对路径，必须在 cd tmp 之前求值
    mlx_mid="$(conf mlx_server.model_dir)"
    ( cd "$TMP" && ~/venvs/llmlab/bin/python ../demo_concurrency.py "http://127.0.0.1:$port" ../configs/serving.yaml mlx "$mlx_mid" )

    kill "$(cat "$TMP/mlx.pid")" 2>/dev/null || true; rm -f "$TMP/mlx.pid"
    echo "mlx server 已停止"
}

run_llama() {
    local port; port=$(conf llama_server.port)
    local model
    model="$HOME/models/gguf/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-$(conf llama_server.model_quant).gguf"
    step "serve" "启动 llama-server（$(conf llama_server.model_quant)，:${port}，-np $(conf llama_server.slots)）"
    nohup llama-server -m "$model" \
        --host "$(conf llama_server.host)" --port "$port" \
        -c "$(conf llama_server.ctx)" -np "$(conf llama_server.slots)" \
        --cache-reuse "$(conf llama_server.cache_reuse)" \
        > "$TMP/llama_server.log" 2>&1 &
    echo $! > "$TMP/llama.pid"
    if ! wait_health "$port" 120; then
        echo "错误：llama server 120s 未就绪，日志尾部：" >&2; tail -15 "$TMP/llama_server.log" >&2
        return 1
    fi
    echo "llama server 就绪（pid $(cat "$TMP/llama.pid")）"

    echo "--- cache 实验 ---"
    ~/venvs/llmlab/bin/python demo_cache_hit.py "http://127.0.0.1:$port" configs/serving.yaml \
        "local" | tee "$TMP/llama_cache.txt"
    echo "--- 并发实验 ---"
    ( cd "$TMP" && ~/venvs/llmlab/bin/python ../demo_concurrency.py "http://127.0.0.1:$port" ../configs/serving.yaml llama local )

    kill "$(cat "$TMP/llama.pid")" 2>/dev/null || true; rm -f "$TMP/llama.pid"
    echo "llama server 已停止"
}

do_apply() {
    step "apply" "确保两份权重就绪（均来自前序实验，缺失则续传）"
    ensure_mlx_model "Qwen3-4B-Instruct-2507-4bit" >/dev/null
    local f
    f="$HOME/models/gguf/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-$(conf llama_server.model_quant).gguf"
    if [[ -s "$f" ]]; then echo "GGUF 就绪：$(du -h "$f" | cut -f1)"
    else
        mkdir -p "$(dirname "$f")"
        curl -fsL --retry 5 --retry-delay 3 -C - --speed-limit 10000 --speed-time 30 \
            -o "$f" "https://hf-mirror.com/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/$(basename "$f")"
    fi
}

do_observe() {
    local env_py
    env_py="$(ensure_llmlab_env)"
    mkdir -p "$TMP"
    "$env_py" -c "import openai" || { echo "错误：openai SDK 未安装" >&2; exit 1; }

    step "observe" "上半场：MLX server"
    run_mlx
    step "observe" "下半场：llama-server"
    run_llama

    cleanup_servers
    step "observe" "汇总：双框架服务对比卡 → results/dual_serving_card.md"
    "$env_py" demo_summary.py "$(pwd)/$TMP" configs/serving.yaml "$HANDSON_ROOT/results/dual_serving_card.md"
    cat "$HANDSON_ROOT/results/dual_serving_card.md"
}

do_clean() {
    step "clean" "清理残留进程与 tmp/"
    cleanup_servers || true
    kill "$(cat "$TMP/mlx.pid" 2>/dev/null)" 2>/dev/null || pkill -f "mlx_lm server" 2>/dev/null || true
    kill "$(cat "$TMP/llama.pid" 2>/dev/null)" 2>/dev/null || pkill -f "llama-server.*$(conf llama_server.port)" 2>/dev/null || true
    rm -rf "$TMP"
    echo "已清理。"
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

#!/usr/bin/env bash
# =============================================================================
# 07 · llama.cpp server —— OpenAI 兼容端点 + prompt cache 命中实测
#
# 用法：./llamacpp_server.sh [apply|observe|clean|all]   （默认 all）
#   apply   确保实验 05 的 Q4_K_M GGUF 就绪
#   observe 起服务（健康检查就绪）→ OpenAI SDK 双模式 → cache 命中实验 → 收服务
#   clean   杀掉残留 server 进程并清理 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

conf() { python3 -c "
import sys, os, yaml
d = yaml.safe_load(open('configs/server.yaml'))
for k in sys.argv[1].split('.'): d = d[k]
print(os.path.expanduser(d) if isinstance(d, str) else d)
" "$1"; }

gguf_dir() { python3 -c "
import os, yaml
print(os.path.expanduser(yaml.safe_load(open('../05_gguf_quant/configs/gguf_quants.yaml'))['gguf']['dir']))
"; }

model_file() { echo "$(gguf_dir)/Qwen3-4B-Instruct-2507-$(conf server.model_quant).gguf"; }

start_server() {
    local port; port=$(conf server.port)
    mkdir -p "$TMP"
    if curl -sf "http://$(conf server.host):$port/health" >/dev/null 2>&1; then
        echo "端口 $port 已有 server 在跑，复用"; return 0
    fi
    step "serve" "启动 llama-server（$(conf server.model_quant)，ctx=$(conf server.ctx)，-np $(conf server.slots)）"
    nohup llama-server \
        -m "$(model_file)" \
        --host "$(conf server.host)" --port "$port" \
        -c "$(conf server.ctx)" -np "$(conf server.slots)" \
        --cache-reuse "$(conf server.cache_reuse)" \
        > "$(conf server.log)" 2>&1 &
    echo $! > "$TMP/server.pid"
    # 健康检查带超时（不用裸 sleep 等模型装载）
    local i
    for i in $(seq 1 120); do
        curl -sf "http://$(conf server.host):$port/health" >/dev/null 2>&1 && break
        [[ $i -eq 120 ]] && { echo "错误：server 120s 未就绪，日志尾部：" >&2; tail -20 "$(conf server.log)" >&2; return 1; }
        sleep 1
    done
    echo "server 就绪（pid $(cat "$TMP/server.pid")，等待 ${i}s）"
}

stop_server() {
    local port; port=$(conf server.port)
    if [[ -f "$TMP/server.pid" ]]; then
        kill "$(cat "$TMP/server.pid")" 2>/dev/null || true
        rm -f "$TMP/server.pid"
        echo "server 已停止"
    else
        pkill -f "llama-server.*$port" 2>/dev/null || true
    fi
}

do_apply() {
    step "apply" "确保 Q4_K_M GGUF 就绪（来自实验 05，缺失则续传）"
    local f; f="$(model_file)"
    if [[ -s "$f" ]]; then
        echo "就绪：$(du -h "$f" | cut -f1)  $f"
    else
        mkdir -p "$(gguf_dir)"
        curl -fsL --retry 5 --retry-delay 3 -C - --speed-limit 10000 --speed-time 30 \
            -o "$f" "https://hf-mirror.com/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/$(basename "$f")"
        echo "下载完成：$(du -h "$f" | cut -f1)"
    fi
}

do_observe() {
    local env_py base
    env_py="$(ensure_llmlab_env)"
    base="http://$(conf server.host):$(conf server.port)"

    start_server

    step "observe" "第一幕：官方 openai SDK 接本地端点（非流式 + 流式）"
    "$env_py" demo_openai_client.py "$base"

    step "observe" "第二幕：prompt cache 命中实验（同前缀四连问）"
    "$env_py" demo_cache_hit.py "$base" configs/server.yaml

    step "observe" "收尾：停服务"
    stop_server
}

do_clean() {
    step "clean" "清理 server 进程与 tmp/"
    stop_server || true
    rm -rf "$TMP"
    echo "已清理。GGUF 权重保留（实验 10/13 复用）。"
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

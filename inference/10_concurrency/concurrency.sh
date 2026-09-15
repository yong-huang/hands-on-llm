#!/usr/bin/env bash
# =============================================================================
# 10 · 并发压测 —— 1/2/4/8 并发梯度打 llama-server，找并发甜点
#
# 用法：./concurrency.sh [apply|observe|clean|all]   （默认 all）
#   apply   确保实验 05 的 Q4_K_M GGUF 就绪
#   observe 起服务（-np 4）→ 1/2/4/8 梯度压测 → 压测卡 → 收服务
#   clean   杀残留进程 + 清 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

conf() { python3 -c "
import sys, os, yaml
d = yaml.safe_load(open('configs/loadgen.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(os.path.expanduser(d) if isinstance(d, str) else d)
" "$1"; }
confj() { python3 -c "
import sys, yaml, json
d = yaml.safe_load(open('configs/loadgen.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(json.dumps(d))
" "$1"; }

cleanup() {
    if [[ -f "$TMP/server.pid" ]]; then
        kill "$(cat "$TMP/server.pid")" 2>/dev/null || true
        rm -f "$TMP/server.pid"
    fi
    pkill -f "llama-server.*$(conf server.port)" 2>/dev/null || true
}

do_apply() {
    step "apply" "确保 Q4_K_M GGUF 就绪（实验 05 产物）"
    local f
    f="$HOME/models/gguf/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-$(conf server.model_quant).gguf"
    if [[ -s "$f" ]]; then
        echo "就绪：$(du -h "$f" | cut -f1)"
    else
        mkdir -p "$(dirname "$f")"
        curl -fsL --retry 5 --retry-delay 3 -C - --speed-limit 10000 --speed-time 30 \
            -o "$f" "https://hf-mirror.com/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/$(basename "$f")"
        echo "下载完成：$(du -h "$f" | cut -f1)"
    fi
}

do_observe() {
    local env_py port model
    env_py="$(ensure_llmlab_env)"
    port=$(conf server.port)
    model="$HOME/models/gguf/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-$(conf server.model_quant).gguf"
    mkdir -p "$TMP"

    if curl -sf "http://$(conf server.host):$port/health" >/dev/null 2>&1; then
        echo "错误：端口 $port 已有服务在跑，先清理孤儿（./concurrency.sh clean 或 pkill）" >&2
        exit 1
    fi

    step "observe" "起 llama-server（-np $(conf server.slots)，ctx $(conf server.ctx)）"
    nohup llama-server -m "$model" \
        --host "$(conf server.host)" --port "$port" \
        -c "$(conf server.ctx)" -np "$(conf server.slots)" \
        --cache-reuse "$(conf server.cache_reuse)" \
        > "$TMP/server.log" 2>&1 &
    echo $! > "$TMP/server.pid"
    local i
    for i in $(seq 1 120); do
        curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
        [[ $i -eq 120 ]] && { echo "server 未就绪，日志尾部：" >&2; tail -15 "$TMP/server.log" >&2; cleanup; exit 1; }
        sleep 1
    done
    echo "server 就绪（${i}s）"

    step "observe" "梯度压测：$(conf sweep.levels) 并发（每级约 1~2 分钟）"
    echo "[看什么] 吞吐何时见顶；P99 TTFT 何时起飞——两线之间就是并发甜点"
    local prompts workers mid
    prompts=$(python3 -c "
import yaml, json
print(json.dumps(yaml.safe_load(open('configs/loadgen.yaml'))['prompts']))")
    mid=$(curl -s "http://127.0.0.1:$port/v1/models" | python3 -c "import json,sys; print(json.load(sys.stdin)['data'][0]['id'])")
    # 循环不变量先求值：conf 读相对路径，进子壳（cd tmp）后就失效了
    reqs="$(conf sweep.reqs_per_worker)"
    mtok="$(conf sweep.max_tokens)"
    for workers in $(confj sweep.levels | python3 -c "import sys,json;[print(x) for x in json.load(sys.stdin)]"); do
        echo "--- 并发 $workers ---"
        ( cd "$TMP" && ~/venvs/llmlab/bin/python ../demo_loadgen.py \
            "http://127.0.0.1:$port" "$mid" "$prompts" "$workers" "$reqs" "$mtok" \
            > "load_${workers}.json" )
        cat "$TMP/load_${workers}.json"
    done

    cleanup

    step "observe" "汇总：并发压测卡 → results/concurrency_card.md"
    "$env_py" demo_summary.py "$(pwd)/$TMP" configs/loadgen.yaml \
        "$HANDSON_ROOT/results/concurrency_card.md"
    cat "$HANDSON_ROOT/results/concurrency_card.md"
}

do_clean() {
    step "clean" "清理 server 进程与 tmp/"
    cleanup
    rm -rf "$TMP"
    echo "已清理。GGUF 权重保留。"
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

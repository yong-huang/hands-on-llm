#!/usr/bin/env bash
# =============================================================================
# 13 · 🏁 服务化收官 —— 正式服务 + 过压测 + 推理实验档案
#
# 用法：./capstone.sh [apply|serve|bench|archive|observe|clean|all]
#   serve   起「最优组合」正式服务（llama-server + Q4_K_M，:8901）
#   bench   复用实验 10 口径压测 → results/service_report.md（服务保持运行）
#   archive 汇编《推理实验档案》→ results/experiment_archive.md
#   observe = serve + bench + archive + 收服务
#   clean   杀服务 + 清 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

conf() { python3 -c "
import sys, os, yaml
d = yaml.safe_load(open('configs/capstone.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(os.path.expanduser(d) if isinstance(d, str) else d)
" "$1"; }
confj() { python3 -c "
import sys, yaml, json
d = yaml.safe_load(open('configs/capstone.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(json.dumps(d))
" "$1"; }

cleanup() {
    if [[ -f "$TMP/server.pid" ]]; then
        kill "$(cat "$TMP/server.pid")" 2>/dev/null || true
        rm -f "$TMP/server.pid"
    fi
    pkill -f "llama-server.*$(conf service.port)" 2>/dev/null || true
}

do_apply() {
    step "apply" "确保收官组合权重就绪（Q4_K_M，实验 05 产物）"
    local f
    f="$HOME/models/gguf/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-$(conf service.model_quant).gguf"
    if [[ -s "$f" ]]; then
        echo "就绪：$(du -h "$f" | cut -f1)"
    else
        mkdir -p "$(dirname "$f")"
        curl -fsL --retry 5 --retry-delay 3 -C - --speed-limit 10000 --speed-time 30 \
            -o "$f" "https://hf-mirror.com/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/$(basename "$f")"
        echo "下载完成：$(du -h "$f" | cut -f1)"
    fi
}

do_serve() {
    local port; port=$(conf service.port)
    if curl -sf "http://$(conf service.host):$port/health" >/dev/null 2>&1; then
        echo "错误：端口 $port 已有服务。./capstone.sh clean 后重试" >&2
        exit 1
    fi
    step "serve" "起正式服务（llama-server + $(conf service.model_quant)，:${port}，-np $(conf service.slots)）"
    mkdir -p "$TMP"
    nohup llama-server \
        -m "$HOME/models/gguf/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-$(conf service.model_quant).gguf" \
        --host "$(conf service.host)" --port "$port" \
        -c "$(conf service.ctx)" -np "$(conf service.slots)" \
        --cache-reuse "$(conf service.cache_reuse)" \
        > "$TMP/server.log" 2>&1 &
    echo $! > "$TMP/server.pid"
    local i
    for i in $(seq 1 120); do
        curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
        [[ $i -eq 120 ]] && { echo "server 未就绪：" >&2; tail -15 "$TMP/server.log" >&2; cleanup; exit 1; }
        sleep 1
    done
    echo "正式服务就绪：http://127.0.0.1:$port/v1 （pid $(cat "$TMP/server.pid")）"
}

do_bench() {
    local env_py port mid
    env_py="$(ensure_llmlab_env)"
    port=$(conf service.port)
    mid=$(curl -s "http://127.0.0.1:$port/v1/models" | python3 -c "import json,sys; print(json.load(sys.stdin)['data'][0]['id'])")
    local prompts reqs mtok
    prompts=$(python3 -c "
import yaml, json
print(json.dumps(yaml.safe_load(open('configs/capstone.yaml'))['prompts']))")
    reqs="$(conf bench.reqs_per_worker)"
    mtok="$(conf bench.max_tokens)"

    step "bench" "收官压测：$(conf bench.levels) 并发梯度"
    for workers in $(confj bench.levels | python3 -c "import sys,json;[print(x) for x in json.load(sys.stdin)]"); do
        echo "--- 并发 $workers ---"
        ( cd "$TMP" && ~/venvs/llmlab/bin/python ../demo_loadgen.py \
            "http://127.0.0.1:$port" "$mid" "$prompts" "$workers" "$reqs" "$mtok" \
            > "load_${workers}.json" )
        cat "$TMP/load_${workers}.json"
    done
    "$env_py" demo_summary.py "$(pwd)/$TMP" configs/capstone.yaml \
        "$HANDSON_ROOT/results/service_report.md"
    cat "$HANDSON_ROOT/results/service_report.md"
}

do_archive() {
    local env_py
    env_py="$(ensure_llmlab_env)"
    step "archive" "汇编《推理实验档案》→ results/experiment_archive.md"
    "$env_py" demo_archive.py "$HANDSON_ROOT" "$HANDSON_ROOT/results/experiment_archive.md"
    echo "档案章节：$(grep -c '^### ' "$HANDSON_ROOT/results/experiment_archive.md") 个实验的数据表"
    # 选型附录（实验 12 的收集器）一并刷新
    ( cd ../12_framework_notes && "$HANDSON_ROOT/inference/12_framework_notes/demo_collect.py" \
        configs/frameworks.yaml "$HANDSON_ROOT" \
        "$HANDSON_ROOT/results/framework_archive_appendix.md" >/dev/null ) || true
}

do_observe() {
    do_serve
    do_bench
    do_archive
    step "observe" "收官：停服务"
    cleanup
}

do_clean() {
    step "clean" "清理服务与 tmp/"
    cleanup
    rm -rf "$TMP"
    echo "已清理。"
}

main() {
    local target="${1:-all}"
    case "${target}" in
        apply)   do_apply ;;
        serve)   do_serve ;;
        bench)   do_bench ;;
        archive) do_archive ;;
        observe) do_observe ;;
        clean)   do_clean ;;
        all)     do_apply; do_observe ;;
        *) echo "可用: apply | serve | bench | archive | observe | clean | all" >&2; exit 1 ;;
    esac
}

main "$@"

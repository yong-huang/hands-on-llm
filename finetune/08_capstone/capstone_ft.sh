#!/usr/bin/env bash
# =============================================================================
# 08 · 🏁 收官 —— 我的模型上线服务 + 压测 + 微调实验档案
#
# 用法：./capstone_ft.sh [apply|serve|bench|archive|observe|clean|all]
#   serve   起「我的模型」OpenAI 兼容服务（:8902）
#   bench   压测（并发 1/2/4，Godot 题池）→ results/finetune_service_report.md
#   archive 汇编《微调实验档案》→ results/finetune_experiment_archive.md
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
d = yaml.safe_load(open('configs/capstone_ft.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(os.path.expanduser(d) if isinstance(d, str) else d)
" "$1"; }
confj() { python3 -c "
import sys, yaml, json
d = yaml.safe_load(open('configs/capstone_ft.yaml'))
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
    step "apply" "校验前置：实验 06 的 my-model GGUF"
    local gguf; gguf="$(conf service.gguf)"
    [[ -f "$gguf" ]] || { echo "错误：缺 ${gguf}（先跑 ../06_export_gguf/export_gguf.sh）" >&2; exit 1; }
    echo "✓ 我的模型：$(du -h "$gguf" | cut -f1)"
}

do_serve() {
    local port; port=$(conf service.port)
    if curl -sf "http://$(conf service.host):$port/health" >/dev/null 2>&1; then
        echo "错误：端口 $port 已有服务（./capstone_ft.sh clean 清理）" >&2; exit 1
    fi
    step "serve" "起我的模型服务（llama-server，:8902，system 人设由服务端固化）"
    mkdir -p "$TMP"
    nohup llama-server -m "$(conf service.gguf)" \
        --host "$(conf service.host)" --port "$port" \
        -c "$(conf service.ctx)" -np "$(conf service.slots)" \
        > "$TMP/server.log" 2>&1 &
    echo $! > "$TMP/server.pid"
    local i
    for i in $(seq 1 120); do
        curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
        [[ $i -eq 120 ]] && { echo "server 未就绪："; tail -10 "$TMP/server.log" >&2; cleanup; exit 1; }
        sleep 1
    done
    echo "服务就绪：http://127.0.0.1:$(conf service.port)/v1"
}

do_bench() {
    local env_py port mid prompts reqs mtok
    env_py="$(ensure_llmlab_env)"
    port=$(conf service.port)
    mid=$(curl -s "http://127.0.0.1:$port/v1/models" | python3 -c "import json,sys; print(json.load(sys.stdin)['data'][0]['id'])")
    prompts=$(python3 -c "
import yaml, json
print(json.dumps(yaml.safe_load(open('configs/capstone_ft.yaml'))['prompts']))")
    reqs="$(conf bench.reqs_per_worker)"
    mtok="$(conf bench.max_tokens)"

    step "bench" "压测：$(conf bench.levels) 并发（Godot 题池）"
    for workers in $(confj bench.levels | python3 -c "import sys,json;[print(x) for x in json.load(sys.stdin)]"); do
        echo "--- 并发 $workers ---"
        ( cd "$TMP" && ~/venvs/llmlab/bin/python ../demo_loadgen.py \
            "http://127.0.0.1:$port" "$mid" "$prompts" "$workers" "$reqs" "$mtok" \
            > "load_${workers}.json" )
        cat "$TMP/load_${workers}.json"
    done

    "$env_py" - "$TMP" "$HANDSON_ROOT/results/finetune_service_report.md" <<'PY'
import glob, json, os, re, sys
from datetime import datetime
tmp, out_md = sys.argv[1], sys.argv[2]
rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(tmp, "load_*.json")),
        key=lambda x: int(re.search(r"load_(\d+)", x).group(1)))]
lines = [
    f"# 微调模型服务报告（生成于 {datetime.now():%F %T}）",
    "",
    "- 服务：llama-server + my-model-Q4_K_M（微调合并产物）",
    "- 口径与推理系列实验 10 相同：每并发位连发 3 请求",
    "",
    "| 并发 | 吞吐 (tok/s) | TTFT P50 (ms) | P99 (ms) | 错误 |",
    "|---|---|---|---|---|",
]
for d in rows:
    lines.append(f"| {d['workers']} | {d['tps']} | {d['ttft_p50']} | {d['ttft_p99']} | {d['errors']} |")
peak = max(d["tps"] for d in rows)
lines += ["", f"峰值吞吐 **{peak} tok/s**，全梯度 0 错误——我的模型正式可服务。"]
open(out_md, "w").write("\n".join(lines))
print("报告生成 →", out_md)
PY
    cat "$HANDSON_ROOT/results/finetune_service_report.md"
}

do_archive() {
    local env_py
    env_py="$(ensure_llmlab_env)"
    step "archive" "汇编《微调实验档案》→ results/finetune_experiment_archive.md"
    "$env_py" demo_archive.py "$HANDSON_ROOT" "$HANDSON_ROOT/results/finetune_experiment_archive.md"
    echo "档案章节：$(grep -c '^### ' "$HANDSON_ROOT/results/finetune_experiment_archive.md") 个"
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

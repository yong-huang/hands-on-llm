#!/usr/bin/env bash
# =============================================================================
# 06 · 合并与导出 GGUF —— 从 LoRA adapter 到"我的模型.gguf"
#
# 用法：./export_gguf.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验底座 + 实验 03 的 adapter + llama-quantize 工具
#   observe fuse 合并 → 导出 F16 GGUF → 量化 Q4_K_M → llama-server 加载验证
#   clean   杀残留服务；删除 fused 中间产物（保留最终 Q4_K_M）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

conf() { python3 -c "
import sys, os, yaml
d = yaml.safe_load(open('configs/export_gguf.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(os.path.expanduser(d) if isinstance(d, str) else d)
" "$1"; }

cleanup() {
    if [[ -f "$TMP/server.pid" ]]; then
        kill "$(cat "$TMP/server.pid")" 2>/dev/null || true
        rm -f "$TMP/server.pid"
    fi
    pkill -f "llama-server.*$(conf verify.port)" 2>/dev/null || true
}

do_apply() {
    step "apply" "校验前置：底座 + adapter + llama-quantize + 转换脚本"
    local m ad
    m="$(conf model)"
    ad="$(conf adapter_dir)"
    [[ -f "$m/config.json" ]] || { echo "错误：底座缺失 ${m}" >&2; exit 1; }
    [[ -d "$ad" && -f "$ad/adapters.safetensors" ]] || {
        echo "错误：缺 ${ad}/adapters.safetensors（先跑 ../03_qlora_train/qlora_train.sh）" >&2; exit 1; }
    command -v llama-quantize >/dev/null || { echo "错误：缺 llama-quantize（brew install llama.cpp）" >&2; exit 1; }
    # llama.cpp 的 HF→GGUF 转换脚本：github 直连不通时走 jsdelivr（锁定 b5153 标签）
    mkdir -p "$TMP"
    local conv="$TMP/convert_hf_to_gguf.py"
    if [[ ! -s "$conv" ]]; then
        curl -fsL --max-time 60 \
            "https://cdn.jsdelivr.net/gh/ggml-org/llama.cpp@b5153/convert_hf_to_gguf.py" \
            -o "$conv" || { echo "错误：转换脚本下载失败（可手动从 llama.cpp 仓库取 convert_hf_to_gguf.py）" >&2; exit 1; }
    fi
    local lines; lines=$(wc -l < "$conv")
    [[ $lines -gt 1500 ]] || { echo "错误：转换脚本不完整（$lines 行）" >&2; exit 1; }
    # 脚本依赖：torch / gguf / sentencepiece（转换一次性使用）
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import torch, gguf, sentencepiece" 2>/dev/null || {
        echo "安装转换依赖（torch / gguf / sentencepiece）..."
        uv pip install --python "$env_py" -q --index-url https://pypi.tuna.tsinghua.edu.cn/simple torch gguf sentencepiece
    }
    echo "✓ 底座 + adapter（$(du -sh "$ad/adapters.safetensors" | cut -f1)）+ 工具链就绪"
}

do_observe() {
    local env_py fused conv
    env_py="$(ensure_llmlab_env)"
    fused="$(conf fused_dir)"
    conv="$TMP/convert_hf_to_gguf.py"
    mkdir -p "$TMP" export

    step "observe" "第一关：fuse —— LoRA 合并回底座并反量化（--dequantize → fp16 约 8GB）"
    echo "[看什么] 不加 --dequantize 会保留 4bit 的 scales/biases 张量，llama.cpp 无法映射"
    "$env_py" -m mlx_lm fuse \
        --model "$(conf model)" \
        --adapter-path "$(conf adapter_dir)" \
        --save-path "$fused" \
        --dequantize
    echo "合并产物（MLX fp16，HF 兼容布局）："
    ls -lh "$fused" | awk 'NR>3{print "  " $5, $9}' | head -6

    step "observe" "第二关：MLX fp16 → GGUF F16（llama.cpp 转换脚本）"
    "$env_py" "$conv" "$fused" --outfile "$(conf gguf_f16)" --outtype f16 2>&1 | tail -2
    ls -lh "$(conf gguf_f16)" | awk '{print "  " $5, $9}'

    step "observe" "第三关：llama-quantize 再量化 → Q4_K_M"
    llama-quantize "$(conf gguf_f16)" "$(conf gguf_q4)" "$(conf quant_type)" 2>&1 | tail -3
    echo "最终产物：$(du -h "$(conf gguf_q4)" | cut -f1)  $(conf gguf_q4)"

    step "observe" "第三关：llama.cpp 加载验证（我的模型答 Godot 题）"
    local port; port=$(conf verify.port)
    nohup llama-server -m "$(conf gguf_q4)" \
        --host 127.0.0.1 --port "$port" -c 4096 \
        > "$TMP/server.log" 2>&1 &
    echo $! > "$TMP/server.pid"
    local i
    for i in $(seq 1 120); do
        curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
        [[ $i -eq 120 ]] && { echo "server 未就绪"; cleanup; exit 1; }
        sleep 1
    done
    curl -s --max-time 90 "http://127.0.0.1:$port/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"my-model\",\"messages\":[{\"role\":\"user\",\"content\":\"$(conf verify.prompt)\"}],\"max_tokens\":240,\"temperature\":0}" \
        | python3 -c "
import json, sys
d = json.load(sys.stdin)
print(d['choices'][0]['message']['content'][:400])" \
        | tee export/verify_output.txt
    cleanup

    step "observe" "汇总：导出产物报告"
    "$env_py" demo_export_report.py export configs/export_gguf.yaml \
        "$HANDSON_ROOT/results/export_gguf_report.md"
    sed -n '/产物/,/^$/p' "$HANDSON_ROOT/results/export_gguf_report.md" | head -10
}

do_clean() {
    step "clean" "杀残留服务；删 fused 中间产物（保留最终 Q4_K_M）"
    cleanup
    rm -rf "$TMP" "$(conf fused_dir)"
    echo "最终产物保留：$(ls -lh "$(conf gguf_q4)" 2>/dev/null | awk '{print $5, $9}')"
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

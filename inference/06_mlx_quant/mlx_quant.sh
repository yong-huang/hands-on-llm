#!/usr/bin/env bash
# =============================================================================
# 06 · MLX 量化与双格式对比 —— 自转 4bit/8bit，与 GGUF 同档对齐
#
# 用法：./mlx_quant.sh [apply|observe|clean|all]   （默认 all）
#   apply   从本地 bf16 自转换 MLX 4bit / 8bit（affine，group 64）
#   observe 自转校验 → 体积表 → MLX 轻量基准 + GGUF llama-bench → 对比卡
#   clean   删除自转产物（可由 bf16 重新生成）与 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

yq() { python3 -c "
import sys, os, yaml
d = yaml.safe_load(open('configs/quant_matrix.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(os.path.expanduser(d) if isinstance(d, str) else d)
" "$1"; }
yqj() { python3 -c "
import sys, yaml, json
d = yaml.safe_load(open('configs/quant_matrix.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(json.dumps(d))
" "$1"; }

do_apply() {
    step "apply" "从本地 bf16 自转换 MLX 4bit / 8bit（首次约几分钟，已有则跳过）"
    local env_py
    env_py="$(ensure_llmlab_env)"
    local c out bits name
    # JSON 数组含空格，不能直接进 for：落盘后逐行读
    mkdir -p "$TMP"
    yqj conversions | python3 -c "import sys,json;[print(json.dumps(x)) for x in json.load(sys.stdin)]" > "$TMP/conversions.jsonl"
    while IFS= read -r c; do
        out=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['out_dir'])" "$c")
        bits=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['q_bits'])" "$c")
        name=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['name'])" "$c")
        if compgen -G "$out/*.safetensors" >/dev/null; then
            echo "$name 已存在：$out"
        else
            echo "转换 ${name}（q_bits=$bits, group=64, affine）..."
            "$env_py" -m mlx_lm convert \
                --hf-path "$(yq source.bf16_dir)" -q \
                --q-bits "$bits" --q-group-size 64 --q-mode affine \
                --mlx-path "$out"
            echo "$name 完成：$(du -sh "$out" | cut -f1)"
        fi
    done < "$TMP/conversions.jsonl"
}

do_observe() {
    local env_py prompts
    env_py="$(ensure_llmlab_env)"
    prompts=$(python3 -c "
import yaml, json
print(json.dumps(yaml.safe_load(open('configs/quant_matrix.yaml'))['bench']['prompts']))")
    local mt wn
    mt=$(yq bench.max_tokens); wn=$(yq bench.warmup)
    mkdir -p "$TMP"

    step "observe" "第〇关：自转 vs 社区版 4bit 是否等价（同 prompt 同种子）"
    "$env_py" - <<PY
from mlx_lm import load
import mlx.core as mx
outs = {}
for tag, d in [("自转", "$(yq conversions.0.out_dir)"), ("社区", "$(yq community_4bit)")]:
    model, tok = load(d)
    mx.random.seed(0)
    r = mx.argmax(model(mx.array([tok.encode("大语言模型的未来是")]))[0, -1]).item()
    outs[tag] = tok.decode([r])
print(outs)
print("首个 token 一致：" + ("是 ✓" if outs["自转"] == outs["社区"] else "否（量化实现细节不同，正常）"))
PY

    step "observe" "第一关：体积全家福"
    {
        echo "bf16 $(du -sh "$(yq source.bf16_dir)" | cut -f1)"
        echo "MLX-4bit社区 $(du -sh "$(yq community_4bit)" | cut -f1)"
        echo "MLX-4bit自转 $(du -sh "$(yq conversions.0.out_dir)" | cut -f1)"
        echo "MLX-8bit自转 $(du -sh "$(yq conversions.1.out_dir)" | cut -f1)"
        ls -lh "$(yq gguf_compare)" | awk '/Q4_K_M|Q8_0/{gsub(".*/", "", $NF); print "GGUF-"$NF, $5}'
    } | tee "$TMP/sizes.txt"

    step "observe" "第二关：MLX 三份权重的 tok/s 与峰值内存（同 harness，实验 04 同款）"
    for d in "$(yq community_4bit)" "$(yq conversions.0.out_dir)" "$(yq conversions.1.out_dir)"; do
        "$env_py" demo_mini_bench.py "$d" "$prompts" "$mt" "$wn" | tee -a "$TMP/mlx_bench.txt"
    done

    step "observe" "第三关：GGUF 两档的 llama-bench（decode tg128）"
    for q in $(yqj gguf_quants | python3 -c "import sys,json;[print(x) for x in json.load(sys.stdin)]"); do
        # llama-bench 的模型名是「Q4_K - Medium」这种带空格写法，直接按 $q 匹配会漏
        case "$q" in
            Q4_K_M) pat="Q4_K " ;;
            Q5_K_M) pat="Q5_K " ;;
            *) pat="$q" ;;
        esac
        llama-bench -m "$(yq gguf_compare)/Qwen3-4B-Instruct-2507-$q.gguf" -p 128 -n 128 2>/dev/null \
            | grep -E "$pat" >> "$TMP/gguf_bench.txt" || true
        echo "$q done"
    done
    cat "$TMP/gguf_bench.txt"

    step "observe" "汇总：双格式对比卡 → results/mlx_gguf_card.md"
    "$env_py" demo_summary.py "$(pwd)/$TMP" configs/quant_matrix.yaml "$HANDSON_ROOT/results/mlx_gguf_card.md"
    cat "$HANDSON_ROOT/results/mlx_gguf_card.md"
}

do_clean() {
    step "clean" "删除自转产物（bf16 可随时重转）与 tmp/"
    rm -rf "$TMP"
    local d1 d2
    d1=$(yq conversions.0.out_dir); d2=$(yq conversions.1.out_dir)
    rm -rf "$d1" "$d2"
    echo "已删除：$d1 $d2"
    echo "社区版 4bit（实验 02 依赖）与 GGUF（实验 05 依赖）保留未动。"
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

#!/usr/bin/env bash
# =============================================================================
# 05 · GGUF 量化家族 —— Q4_K_M / Q5_K_M / Q8_0 三档的体积、速度、质量三角
#
# 用法：./gguf_quant.sh [apply|observe|clean|all]   （默认 all）
#   apply   备齐同一权重的三档 GGUF（unsloth 镜像，断点续传）
#   observe 体积表 → llama-bench 速度 → 困惑度 → 同题答案并排 → 汇总卡
#   clean   GGUF 供实验 07/10/13 复用，默认保留（见 README §7）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

# 读声明式清单：档位/参数全在 configs/gguf_quants.yaml
read_field() { python3 -c "
import sys, yaml
d = yaml.safe_load(open('configs/gguf_quants.yaml'))
path = sys.argv[1].split('.')
v = d
for k in path: v = v[k]
print(v)
" "$1"; }

do_apply() {
    local dir prefix
    dir=$(read_field gguf.dir); dir=$(python3 -c "import os,sys;print(os.path.expanduser(sys.argv[1]))" "$dir")
    prefix=$(read_field gguf.repo | cut -d/ -f2)
    mkdir -p "$dir" "$TMP"

    step "apply" "备齐三档 GGUF（同一权重，只变量化档位）"
    local q f
    for q in Q4_K_M Q5_K_M Q8_0; do
        f="Qwen3-4B-Instruct-2507-$q.gguf"
        if [[ -s "$dir/$f" ]]; then
            echo "$q 已就绪：$(du -h "$dir/$f" | cut -f1)"
        else
            # -C - 断点续传；--speed-* 防连接僵死（30 秒低于 10KB/s 即断开重试）
            curl -fsL --retry 5 --retry-delay 3 -C - \
                --speed-limit 10000 --speed-time 30 \
                -o "$dir/$f" \
                "https://hf-mirror.com/unsloth/$prefix/resolve/main/$f"
            echo "$q 下载完成：$(du -h "$dir/$f" | cut -f1)"
        fi
    done
}

do_observe() {
    mkdir -p "$TMP"
    local dir prefix q f
    dir=$(python3 -c "import os,yaml;print(os.path.expanduser(yaml.safe_load(open('configs/gguf_quants.yaml'))['gguf']['dir']))")
    local pp tg
    pp=$(read_field bench.pp_tokens); tg=$(read_field bench.tg_tokens)

    step "observe" "第一关：体积（同一模型，差 1.7 倍）"
    ls -lh "$dir"/Qwen3-4B-Instruct-2507-*.gguf | awk '{print $5, $9}' | tee "$TMP/sizes.txt"

    step "observe" "第二关：速度（llama-bench，pp=prefill 512 / tg=decode 128）"
    for q in Q4_K_M Q5_K_M Q8_0; do
        f="$dir/Qwen3-4B-Instruct-2507-$q.gguf"
        echo "--- $q ---"
        llama-bench -m "$f" -p "$pp" -n "$tg" 2>/dev/null | tee "$TMP/bench_$q.txt"
    done

    step "observe" "第三关：困惑度（configs/ppl_corpus.txt 固定语料，只看三档相对值）"
    rm -f "$TMP/ppl.txt" "$TMP/answers.txt"
    local ctx
    ctx=$(read_field ppl.ctx)
    for q in Q4_K_M Q5_K_M Q8_0; do
        f="$dir/Qwen3-4B-Instruct-2507-$q.gguf"
        # llama.cpp 的统计走 stderr：必须 2>&1 合并后再抓
        ppl_line=$(llama-perplexity -m "$f" -f "$(read_field ppl.corpus)" -c "$ctx" 2>&1 \
              | grep -oE "Final estimate: PPL = [0-9.]+" | tail -1) || true
        echo "$q ${ppl_line#*= }" | tee -a "$TMP/ppl.txt"
    done

    step "observe" "第四关：同题答案并排（temp=0，肉眼审质量）"
    local question q f out_file i=0
    python3 -c "import yaml; [print(q) for q in yaml.safe_load(open('configs/gguf_quants.yaml'))['questions']]" > "$TMP/questions.txt"
    while IFS= read -r question; do
        i=$((i + 1))
        for q in Q4_K_M Q5_K_M Q8_0; do
            f="$dir/Qwen3-4B-Instruct-2507-$q.gguf"
            # llama-completion 会回显 prompt：按 题×档位 独立落盘，避免覆盖
            out_file="$TMP/ans_${q}_$i.txt"
            llama-completion -m "$f" -no-cnv -p "$question" -n 160 --temp 0 > "$out_file" 2>/dev/null || true
            {
                echo ">>> 问题：$question"
                echo "--- $q ---"
                sed 's/\[end of text\]//' "$out_file" | head -c 500
                echo
            } >> "$TMP/answers.txt"
        done
    done < "$TMP/questions.txt"
    cat "$TMP/answers.txt"

    step "observe" "汇总：量化三角卡 → results/gguf_quant_card.md"
    local env_py out
    env_py="$(ensure_llmlab_env)"
    out="$HANDSON_ROOT/results/gguf_quant_card.md"
    "$env_py" demo_summary.py "$(pwd)/$TMP" configs/gguf_quants.yaml "$out"
    cat "$out"
}

do_clean() {
    step "clean" "清理与保留策略"
    rm -rf "$TMP"
    echo "已清理 tmp/。GGUF 三档供实验 07/10/13 复用，默认保留："
    echo "  手动删除：rm -rf ~/models/gguf/Qwen3-4B-Instruct-2507-GGUF"
    echo "  汇总卡 results/gguf_quant_card.md 是对照组数据，随仓库提交"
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

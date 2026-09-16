#!/usr/bin/env bash
# =============================================================================
# 05 · 超参小实验 —— r×lr 网格 + 数据混合整改复测（回应实验 04 的遗忘发现）
#
# 用法：./hyperparams.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验前置（底座/Godot 数据/实验 04 报告），构建混合数据集
#   observe 4 组网格各 200 步 → 汇总表 → 用最优组混合重训 → 实验复测
#   clean   清 tmp/（网格只留结论卡，checkpoint 全部丢弃）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

conf() { python3 -c "
import sys, os, yaml
d = yaml.safe_load(open('configs/hyperparams.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(os.path.expanduser(d) if isinstance(d, str) else d)
" "$1"; }
confj() { python3 -c "
import sys, yaml, json
d = yaml.safe_load(open('configs/hyperparams.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(json.dumps(d))
" "$1"; }

model_dir() { python3 -c "
import os, yaml
print(os.path.expanduser(yaml.safe_load(open('configs/hyperparams.yaml'))['model']))"; }

ENV_PY="$(ensure_llmlab_env)"

build_mixed_data() {
    # Godot train + 通用对答（来自实验 01 的语料，挂同一 system）→ 混合训练集
    local godot="$1" n_general="$2" out="$3"
    mkdir -p "$out"
    ENV_PY="$ENV_PY" GODOT="$godot" N_GENERAL="$n_general" OUT="$out" \
    "$ENV_PY" - <<'PY'
import json, os, shutil, sys
sys.path.insert(0, os.path.abspath("../01_lora_smoke"))
from demo_toy_data import PAIRS

godot_dir = os.environ["GODOT"]
n_general = int(os.environ["N_GENERAL"])
out_dir = os.environ["OUT"]

godot = [json.loads(l) for l in open(os.path.join(godot_dir, "train.jsonl"))]
system = godot[0]["messages"][0]["content"]
general = [{"messages": [
    {"role": "system", "content": system},
    {"role": "user", "content": q},
    {"role": "assistant", "content": a},
]} for q, a in PAIRS[:n_general]]
mixed = godot + general
with open(os.path.join(out_dir, "train.jsonl"), "w", encoding="utf-8") as f:
    for r in mixed:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
shutil.copy(os.path.join(godot_dir, "valid.jsonl"), os.path.join(out_dir, "valid.jsonl"))
print(f"混合数据：godot {len(godot)} + 通用 {len(general)} = {len(mixed)} 条")
PY
}

run_one() { # $1=model $2=data $3=r $4=lr $5=tag
    local m="$1" data="$2" r="$3" lr="$4" tag="$5"
    if [[ -f "tmp/grid_$tag.json" ]]; then
        echo "--- ${tag}：已有结果，跳过（删 tmp/grid_$tag.json 可重训）---"
        return 0
    fi
    echo "--- ${tag}（r=${r} lr=${lr}）---"
    "$ENV_PY" -m mlx_lm lora \
        --model "$m" --train --data "$data" \
        --fine-tune-type lora --num-layers -1 \
        --iters "$(conf grid.iters)" --batch-size "$(conf grid.batch_size)" \
        --learning-rate "$lr" --max-seq-length "$(conf grid.max_seq_length)" \
        --steps-per-report "$(conf grid.steps_per_report)" \
        --steps-per-eval "$(conf grid.steps_per_eval)" \
        --adapter-path "$TMP/adapter_$tag" \
        --save-every "$(conf grid.save_every)" \
        --mask-prompt --seed 0 \
        > "$TMP/log_$tag.txt" 2>&1 \
        || { echo "训练失败：$tag"; tail -8 "$TMP/log_$tag.txt"; return 1; }
    local tl vl its
    tl=$(grep -a -oE "Train loss [0-9.]+" "$TMP/log_$tag.txt" | tail -1 | grep -oE "[0-9.]+")
    vl=$(grep -a -oE "Val loss [0-9.]+" "$TMP/log_$tag.txt" | grep -oE "[0-9.]+" | sort -g | head -1)
    its=$(grep -a -oE "It/sec [0-9.]+" "$TMP/log_$tag.txt" | tail -1 | grep -oE "[0-9.]+")
    TAG="$tag" R="$r" LR="$lr" TL="$tl" VL="$vl" ITS="$its" \
    python3 -c '
import json, os
d = {"tag": os.environ["TAG"], "r": int(os.environ["R"]), "lr": float(os.environ["LR"]),
     "train_loss": float(os.environ["TL"]), "val_best": float(os.environ["VL"]),
     "it_s": float(os.environ["ITS"])}
path = os.path.join("tmp", "grid_" + d["tag"] + ".json")
json.dump(d, open(path, "w"))
print("  Train %.3f | best Val %.3f | %.2f it/s" % (d["train_loss"], d["val_best"], d["it_s"]))'
}

do_apply() {
    step "apply" "校验前置：底座 + Godot 数据集 + 实验 04 的评估报告"
    local m godot report
    m="$(model_dir)"
    godot="$(conf godot_data)"
    report="$HANDSON_ROOT/results/finetune_eval_report.md"
    [[ -f "$m/config.json" ]] || { echo "错误：底座缺失 ${m}（跑 inference/02_first_model）" >&2; exit 1; }
    [[ -f "$godot/train.jsonl" ]] || { echo "错误：缺 $godot/train.jsonl（跑 ../02_dataset/dataset.sh）" >&2; exit 1; }
    [[ -f "$report" ]] || { echo "错误：缺 ${report}（先跑 ../04_eval/eval.sh）" >&2; exit 1; }
    echo "✓ 前置齐全"

    step "apply" "构建混合数据集：Godot 90 条 + 通用 $(conf remix.general_pairs) 条"
    build_mixed_data "$godot" "$(conf remix.general_pairs)" "$TMP/mixed_data"
}

do_observe() {
    mkdir -p "$TMP"
    local m godot
    m="$(model_dir)"
    godot="$(conf godot_data)"

    step "observe" "网格：4 组 × 200 步（约 15 分钟）"
    echo "[看什么] lr 与 r 谁对 Val loss 影响更大——一次只变一组参数"
    local best_tag="" best_val=""
    confj grid.configs | python3 -c "import sys,json;[print(json.dumps(x)) for x in json.load(sys.stdin)]" > "$TMP/grid_configs.jsonl"
    while IFS= read -r c; do
        local r lr tag
        r=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['r'])" "$c")
        lr=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['lr'])" "$c")
        tag=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['tag'])" "$c")
        run_one "$m" "$godot" "$r" "$lr" "$tag"
        local v
        v=$(python3 -c "import json;print(json.load(open('tmp/grid_$tag.json'))['val_best'])")
        if [[ -z "$best_val" ]] || python3 -c "import sys; sys.exit(0 if float('$v') < float('$best_val') else 1)"; then
            best_val="$v"; best_tag="$tag"
        fi
    done < "$TMP/grid_configs.jsonl"
    echo "网格最优：${best_tag}（Val loss ${best_val}）"

    step "observe" "整改复测：最优超参 × 混合数据重训"
    run_one "$m" "$TMP/mixed_data" \
        "$(python3 -c "import json;print(json.load(open('tmp/grid_$best_tag.json'))['r'])")" \
        "$(python3 -c "import json;print(json.load(open('tmp/grid_$best_tag.json'))['lr'])")" \
        "remix" || echo "警告：整改重训失败，复测跳过"

    step "observe" "复测评估：实验 04 同口径打分（结果 v2）"
    if [[ -f "$TMP/adapter_remix/adapters.safetensors" ]]; then
        "$ENV_PY" ../04_eval/demo_eval.py "$m" "$TMP/adapter_remix" \
            ../04_eval/configs/eval_sets.yaml \
            "$HANDSON_ROOT/results/finetune_eval_report_v2.md" \
            > "$TMP/retest_raw.log" 2>&1 && echo "复测评估完成" \
            || { echo "复测评估失败："; tail -6 "$TMP/retest_raw.log"; }
    else
        echo "跳过：整改 adapter 未产出"
    fi

    step "observe" "汇总：超参网格卡 + 整改对比"
    "$ENV_PY" demo_grid_summary.py "$(pwd)/$TMP" "$HANDSON_ROOT/results/hyperparams_card.md"
    cat "$HANDSON_ROOT/results/hyperparams_card.md"
}

do_clean() {
    step "clean" "清理 tmp/（网格 checkpoint 全部丢弃，只保留结论卡）"
    rm -rf "$TMP"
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

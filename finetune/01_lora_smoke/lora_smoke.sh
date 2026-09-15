#!/usr/bin/env bash
# =============================================================================
# 01 · LoRA 数学直觉 + smoke run —— 手算参数量对账 + 100 步真训验证管线
#
# 用法：./lora_smoke.sh [apply|observe|clean|all]   （默认 all）
#   apply   生成玩具数据集 + 确认底座与依赖就绪
#   observe 参数量手算对账 → 100 步 smoke 训练 → loss 下降断言
#   clean   删 adapters/ 与 tmp/（玩具产物，无保留价值）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

conf() { python3 -c "
import sys, os, yaml
d = yaml.safe_load(open('configs/lora_smoke.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(os.path.expanduser(d) if isinstance(d, str) else d)
" "$1"; }

model_dir() { python3 -c "
import os, yaml
print(os.path.expanduser(yaml.safe_load(open('configs/lora_smoke.yaml'))['model']))"; }

do_apply() {
    local env_py
    env_py="$(ensure_llmlab_env)"
    step "apply" "确认 4bit 底座就绪（复用推理系列实验 02 的下载）"
    local m; m="$(model_dir)"
    [[ -f "$m/config.json" ]] || { echo "错误：底座缺失 ${m}，先跑 inference/02_first_model" >&2; exit 1; }
    echo "底座：${m}"

    step "apply" "生成玩具数据集（40 条通用对答，chat 格式）"
    mkdir -p "$TMP"
    "$env_py" demo_toy_data.py "$TMP/toy_data" configs/lora_smoke.yaml
}

do_observe() {
    local env_py m r
    env_py="$(ensure_llmlab_env)"
    m="$(model_dir)"
    r="$(conf lora.r)"
    mkdir -p "$TMP"

    step "observe" "第一关：LoRA 参数量手算 vs 实测对账（r=${r}，全层挂旁路）"
    echo "[看什么] 手算公式 r×(in+out) 逐层累加，与 adapters.safetensors 实测对账"
    "$env_py" demo_param_check.py "$m" "$TMP/adapters_check" 2>/dev/null | head -3 || true
    # 对账需要训练产物，先训练再完整对账

    step "observe" "第二关：100 步 smoke 训练（QLoRA：4bit 底座 + LoRA）"
    echo "[看什么] Iter 0 的 loss 与 Iter 100 的 loss——验收线：loss 有下降"
    "$env_py" -m mlx_lm lora \
        --model "$m" \
        --train \
        --data "$TMP/toy_data" \
        --fine-tune-type lora \
        --num-layers -1 \
        --iters "$(conf train.iters)" \
        --batch-size "$(conf train.batch_size)" \
        --learning-rate "$(conf train.learning_rate)" \
        --max-seq-length "$(conf train.max_seq_length)" \
        --steps-per-report "$(conf train.steps_per_report)" \
        --steps-per-eval "$(conf train.steps_per_eval)" \
        --adapter-path "$TMP/adapters" \
        --save-every "$(conf train.save_every)" \
        --mask-prompt \
        --seed "$(conf train.seed)" \
        2>&1 | tee "$TMP/train.log" | grep -E "^Iter|Val loss| adapters" || true

    step "observe" "第三关：参数量对账（用真实训练产物）"
    "$env_py" demo_param_check.py "$m" "$TMP/adapters" "$r"
    grep -E "^Iter" "$TMP/train.log" | tail -3

    step "observe" "验收断言：loss 有下降"
    "$env_py" - "$TMP/train.log" <<'PY'
import re, sys
losses = [float(m) for m in re.findall(r"Iter \d+: Train loss ([\d.]+)", open(sys.argv[1]).read())]
assert losses, "训练日志里没有 loss 行"
first, last = losses[0], losses[-1]
print(f"首报 loss={first:.4f} → 末报 loss={last:.4f}（{len(losses)} 个报告点）")
assert last < first, "loss 未下降——训练管线或数据有问题"
print("验收通过 ✓：loss 有下降，管线畅通")
PY
}

do_clean() {
    step "clean" "删除玩具产物（adapters 与 tmp）"
    rm -rf "$TMP"
    echo "已清理。底座模型保留（复用推理系列下载）。"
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

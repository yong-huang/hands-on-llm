#!/usr/bin/env bash
# =============================================================================
# 03 · QLoRA 正式训练 —— Godot 数据集上的真训：loss 曲线 + checkpoint 管理
#
# 用法：./qlora_train.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验底座与数据集（实验 02 产物）就绪
#   observe 600 步 QLoRA 训练（挂机约 5~6 分钟）→ loss 曲线 → 训练卡
#   clean   删 adapters/ 与 tmp/（checkpoint 是实验 04/06 的输入，默认保留）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"
ADAPTERS="adapters"

conf() { python3 -c "
import sys, os, yaml
d = yaml.safe_load(open('configs/qlora_train.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(os.path.expanduser(d) if isinstance(d, str) else d)
" "$1"; }

do_apply() {
    step "apply" "校验前置：4bit 底座 + 实验 02 数据集"
    local m data
    m="$(conf model)"
    data="$(conf data_dir)"
    [[ -f "$m/config.json" ]] || { echo "错误：底座缺失 ${m}（跑 inference/02_first_model）" >&2; exit 1; }
    [[ -f "$data/train.jsonl" ]] || {
        echo "错误：缺 $data/train.jsonl —— 先跑 ../02_dataset/dataset.sh" >&2; exit 1; }
    echo "✓ 底座与数据集就绪（train $(wc -l < "$data/train.jsonl") 条）"
}

do_observe() {
    local env_py m
    env_py="$(ensure_llmlab_env)"
    m="$(conf model)"
    mkdir -p "$TMP" "$ADAPTERS"

    step "observe" "QLoRA 训练：$(conf train.iters) 步（插电源、别合盖；约 5~6 分钟）"
    echo "[看什么] Train loss 逐段下降；Val loss 是否回升（过拟合信号）；It/sec 与 Peak mem"
    "$env_py" -m mlx_lm lora \
        --model "$m" \
        --train \
        --data "$(conf data_dir)" \
        --fine-tune-type lora \
        --num-layers -1 \
        --iters "$(conf train.iters)" \
        --batch-size "$(conf train.batch_size)" \
        --learning-rate "$(conf train.learning_rate)" \
        --max-seq-length "$(conf train.max_seq_length)" \
        --steps-per-report "$(conf train.steps_per_report)" \
        --steps-per-eval "$(conf train.steps_per_eval)" \
        --adapter-path "$ADAPTERS" \
        --save-every "$(conf train.save_every)" \
        --mask-prompt \
        --seed "$(conf train.seed)" \
        2>&1 | tee "$TMP/train.log" | grep -E "^Iter [0-9]+: (Train|Val|Saved)" || true
    # 训练结束会把最终权重写进 adapters/adapters.safetensors
    cp "$ADAPTERS"/0*_adapters.safetensors "$TMP/" 2>/dev/null || true

    step "observe" "解析日志：loss 曲线 + 训练卡"
    "$env_py" demo_loss_curve.py "$TMP/train.log" "$ADAPTERS" "$HANDSON_ROOT/results"

    step "observe" "checkpoint 清单（实验 04 评估 / 实验 06 导出的输入）"
    ls -la "$ADAPTERS" | awk 'NR>3{print $5, $9}'
}

do_clean() {
    step "clean" "清理 tmp/（adapters/ 是后续实验的输入，默认保留）"
    rm -rf "$TMP"
    echo "删除 adapters 的命令：rm -rf ${ADAPTERS}（实验 04/06 会失效）"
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

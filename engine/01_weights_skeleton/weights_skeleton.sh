#!/usr/bin/env bash
# =============================================================================
# 01 · 工程骨架与权重文件 —— 不碰张量数据，只读 header 把权重家底摸清
#
# 用法：./weights_skeleton.sh [apply|observe|clean|all]   （默认 all）
#   apply   确保 Qwen3-0.6B 就位 → header 对账 diff=0 → 精度探针 → 报告落盘 results/
#   observe 重跑对账摘要（秒级、零张量加载），并展示两份报告的位置与要点
#   clean   删除本实验产出的两份报告，回到实验前状态（模型权重保留）
#
# 本实验同时交付自研引擎的载体骨架：engine/minivll/（weights.py 是第一个模块，
# 实验 05 的加载器直接复用它的 expected_inventory / to_minivll_name）。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
# 公共脚本：解析 Python 环境 / 网络回落 / 模型下载（全系列共用）
source ../../scripts/load_resources.sh

MODEL_REPO="Qwen/Qwen3-0.6B"
INV_REPORT="$HANDSON_ROOT/results/engine_01_weight_inventory.md"
PREC_REPORT="$HANDSON_ROOT/results/engine_01_precision_card.md"
# 自研引擎包在本线的 engine/minivll/，挂上 PYTHONPATH 才能以 `python -m minivll` 运行
export PYTHONPATH="$HANDSON_ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "确保 $MODEL_REPO 就位（ModelScope 主通道，已下载则秒级跳过）"
    local model_dir
    model_dir=$(ensure_modelscope_model "$MODEL_REPO")
    echo "权重目录: $model_dir"
    ls -lh "$model_dir"/model*.safetensors | awk '{print "  " $9 "  " $5}'

    step "apply" "header 只读对账：全部权重的名字/形状/精度 vs config.json 推算值"
    # 验收 ①：不加载任何张量数据，对账 diff 必须为 0（缺失/多出/形状不符都会非零退出）
    local env_py
    env_py=$(llm_python)
    "$env_py" -m minivll.weights "$model_dir" --report "$INV_REPORT"

    step "apply" "精度探针：tied 冗余深验证 + fp32/fp16/bf16 同算子对比"
    # 验收 ②：三精度数值对比表落盘（这是实验 03-05 数值容差的依据）
    "$env_py" "$HANDSON_ROOT/engine/01_weights_skeleton/precision_probe.py" \
        "$model_dir" --out "$PREC_REPORT" | tail -12

    step "apply" "产出物归档"
    echo "权重对账报告: $INV_REPORT"
    echo "精度探针报告: $PREC_REPORT"
}

do_observe() {
    step "observe" "重跑对账摘要（只读 header，秒级）"
    local env_py model_dir
    env_py=$(llm_python)
    model_dir="$MODELS_DIR/${MODEL_REPO##*/}"
    "$env_py" -m minivll.weights "$model_dir" --quiet

    step "observe" "两份报告的位置与要点"
    if [[ -f "$INV_REPORT" ]]; then
        echo "--- $(basename "$INV_REPORT") 头部 ---"
        head -8 "$INV_REPORT"
    else
        echo "（尚无对账报告，先跑 ./weights_skeleton.sh apply）"
    fi
    echo
    if [[ -f "$PREC_REPORT" ]]; then
        echo "--- $(basename "$PREC_REPORT") 误差表 ---"
        sed -n '/dtype | 设备/,/^$/p' "$PREC_REPORT" | head -10
    else
        echo "（尚无精度报告，先跑 ./weights_skeleton.sh apply）"
    fi
}

do_clean() {
    step "clean" "删除本实验产出的两份报告，回到实验前状态"
    rm -f "$INV_REPORT" "$PREC_REPORT"
    echo "已删除："
    echo "  $(basename "$INV_REPORT")"
    echo "  $(basename "$PREC_REPORT")"
    echo "注：~/models/Qwen3-0.6B 权重（~1.4GB）保留——后续 19 个实验都要用，"
    echo "    确要删除：rm -rf ~/models/Qwen3-0.6B"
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

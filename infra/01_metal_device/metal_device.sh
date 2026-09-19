#!/usr/bin/env bash
# =============================================================================
# 01 · Metal 设备查询与计算环境 —— AI Infra 的第一课：认识你的"GPU"
#
# CUDA 原项目在这台 Mac 上不可运行（Apple Silicon 无 N 卡）；本系列将其
# 平行迁移到 Metal/MLX——概念一一对应，README 附完整对照表。
#
# 用法：./metal_device.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 venv 与 MLX/torch 环境（AI Infra 系列的运行前置）
#   observe 设备查询 + CUDA↔Metal 对照表 + GPU 冒烟算力
#   clean   清 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

do_apply() {
    step "apply" "校验 AI Infra 运行环境（复用推理系列的 llmlab venv）"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import mlx.core, torch, matplotlib" 2>/dev/null || {
        echo "错误：缺 mlx/torch/matplotlib" >&2; exit 1; }
    "$env_py" -c "import mlx.core as mx; print('MLX device:', mx.default_device())"
    "$env_py" -c "import torch; print('torch MPS:', torch.backends.mps.is_available())"
}

do_observe() {
    local env_py
    env_py="$(ensure_llmlab_env)"
    mkdir -p "$TMP"

    step "observe" "设备查询 + CUDA↔Metal 对照 + GPU 冒烟（对照 deviceQuery）"
    echo "[看什么] 统一内存大小、GPU 冒烟有效带宽（后续实验的算力基线）"
    "$env_py" demo_device_query.py configs/device_probe.yaml
}

do_clean() {
    step "clean" "清理 tmp/"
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

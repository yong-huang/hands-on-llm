#!/usr/bin/env bash
# =============================================================================
# 02 · 第一个本地模型 —— 从 ModelScope 下载 Qwen3 小杯，双路线跑出第一句话，
#                      并解剖模型文件验证「大小 ≈ 参数量 × 字节数」
#
# 用法：./first_model.sh [apply|observe|clean|all]   （默认 all）
#   apply   按 configs/models.yaml 清单备齐三份权重（bf16 / MLX 4bit / ollama）
#   observe 模型文件解剖 + mlx_lm 与 ollama 两条路线各生成一次
#   clean   清理实验临时产物（共享权重默认保留，见 README §7）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }

# 读声明式清单：脚本不硬编码模型名/路径，改 configs/models.yaml 即可换底座
read_manifest() {
    python3 - "$HANDSON_ROOT/inference/02_first_model/configs/models.yaml" <<'PY'
import os, sys, yaml
m = yaml.safe_load(open(sys.argv[1]))["workhorse"]
print(m["bf16"]["repo"])
print(os.path.expanduser(m["bf16"]["dir"]))
print(m["mlx_4bit"]["repo"].split("/")[-1])
print(os.path.expanduser(m["mlx_4bit"]["dir"]))
print(m["ollama_ref"])
PY
}

do_apply() {
    local bf16_repo bf16_dir mlx_short mlx_dir ollama_ref
    local mf; mf=$(mktemp)
    read_manifest > "$mf"; printf '\0' >> "$mf"
    IFS=$'\n' read -r -d '' bf16_repo bf16_dir mlx_short mlx_dir ollama_ref < "$mf"
    rm -f "$mf"

    step "apply" "bf16 全精度权重（ModelScope 直连，约 8GB，已有则秒过）"
    ensure_modelscope_model "$bf16_repo" >/dev/null

    step "apply" "MLX 4bit 量化权重（hf-mirror 断点续传，约 2.4GB）"
    ensure_mlx_model "$mlx_short" >/dev/null
    echo "就绪：$(du -sh "$mlx_dir" | cut -f1)  $mlx_dir"

    step "apply" "ollama 模型（官方库 qwen3:4b，约 2.6GB，已有则秒过）"
    if ollama show "$ollama_ref" >/dev/null 2>&1; then
        echo "$ollama_ref 已在本地 ollama 库中"
    elif ollama pull "$ollama_ref"; then
        echo "pull 完成"
    else
        # 预期失败：registry.ollama.ai 可能不可达——这不阻塞本实验主线（MLX 路线）
        echo "警告：ollama pull 失败（网络），后续 ollama 环节将跳过；GGUF 路线见实验 05"
    fi
}

do_observe() {
    local bf16_repo bf16_dir mlx_short mlx_dir ollama_ref
    local mf; mf=$(mktemp)
    read_manifest > "$mf"; printf '\0' >> "$mf"
    IFS=$'\n' read -r -d '' bf16_repo bf16_dir mlx_short mlx_dir ollama_ref < "$mf"
    rm -f "$mf"
    local env_py
    env_py="$(ensure_llmlab_env)"

    step "observe" "模型文件解剖：一个『模型』到底由什么组成"
    "$env_py" demo_anatomy.py "$bf16_dir" "$mlx_dir"

    step "observe" "路线一：mlx_lm 直接对话（本系列主力路线）"
    echo "[看什么] 末尾的 Prompt-tokens / generation-tokens/s / peak memory 三行统计"
    "$env_py" -m mlx_lm generate \
        --model "$mlx_dir" \
        --prompt "用一句话解释：什么是大模型推理？" \
        --max-tokens 120 --temp 0 --seed 0 2>&1 | tail -8

    step "observe" "路线二：ollama 托管模型对话（模型管家路线）"
    echo "[看什么] 与路线一回答的『风格差异』——注意它是原版 Qwen3-4B，可能带思考过程"
    if ollama show "$ollama_ref" >/dev/null 2>&1; then
        # --think=false：原版 Qwen3 支持，别再依赖在 prompt 里写 /no_think
        # 原始输出留档；展示层只保留最后一个 </think> 之后的正文，
        # 隐藏思考尾巴与标签（原始输出含 think 残留，可对照留档文件）
        local raw; raw=$(mktemp)
        ollama run "$ollama_ref" --think=false --verbose \
            "用一句话解释：什么是大模型推理？" > "$raw" 2>&1 || true
        LC_ALL=C sed 's/\x1b\[[0-9;?]*[a-zA-Z]//g' "$raw" \
            | awk '/<\/think>/{s=NR+1} {a[NR]=$0} END{for(i=(s?s:1);i<=NR;i++) print a[i]}' \
            | sed -E 's|</?think>||g' | grep -vE "^[[:space:]]*$" | tail -12
    else
        echo "跳过：$ollama_ref 不在本地库（apply 阶段 pull 失败）；可先读实验 05 的 GGUF 路线"
    fi
}

do_clean() {
    step "clean" "清理实验临时产物"
    echo "本实验没有产生临时文件，无需清理。"
    echo "共享权重（~/models/ 与 ollama 库）供实验 03-13 复用，默认保留："
    echo "  手动删除 ollama 模型 : ollama rm qwen3:4b"
    echo "  手动删除权重目录     : rm -rf ~/models/Qwen3-4B-Instruct-2507 ~/models/mlx"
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

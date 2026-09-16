#!/usr/bin/env bash
# =============================================================================
# 03 · Tokenizer 与采样参数 —— 文本怎么变成 token，概率怎么变成你想要的回答
#
# 用法：./tokenizer_sampling.sh [apply|observe|clean|all]   （默认 all）
#   apply   备齐 bf16（要它的 tokenizer.json）与 MLX 4bit 权重
#   observe 分词对照表 → 采样阶梯 → 采样网格三连演示
#   clean   本实验无临时产物
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }

# 与实验 02 同一份清单：底座不变，数据才可比
read_paths() {
    python3 - "$HANDSON_ROOT/inference/02_first_model/configs/models.yaml" <<'PY'
import os, sys, yaml
m = yaml.safe_load(open(sys.argv[1]))["workhorse"]
print(os.path.expanduser(m["bf16"]["dir"]))
print(os.path.expanduser(m["mlx_4bit"]["dir"]))
PY
}

do_apply() {
    local bf16_dir mlx_dir
    local mf; mf=$(mktemp)
    read_paths > "$mf"; printf '\0' >> "$mf"
    IFS=$'\n' read -r -d '' bf16_dir mlx_dir < "$mf"
    rm -f "$mf"

    step "apply" "确保底座权重就绪（与实验 02 共用，已下载则秒过）"
    ensure_modelscope_model "Qwen/Qwen3-4B-Instruct-2507" >/dev/null
    ensure_mlx_model "Qwen3-4B-Instruct-2507-4bit" >/dev/null
    echo "bf16: $bf16_dir"
    echo "4bit: $mlx_dir"
}

do_observe() {
    local bf16_dir mlx_dir
    local mf; mf=$(mktemp)
    read_paths > "$mf"; printf '\0' >> "$mf"
    IFS=$'\n' read -r -d '' bf16_dir mlx_dir < "$mf"
    rm -f "$mf"
    local env_py
    env_py="$(ensure_llmlab_env)"

    step "observe" "第一幕：中英文分词对照（token ≠ 字）"
    "$env_py" demo_tokenizer.py "$bf16_dir"

    step "observe" "第二幕 + 第三幕：采样阶梯与采样网格（首次加载模型约半分钟）"
    "$env_py" demo_sampling.py "$mlx_dir" configs/sampling.yaml 6
}

do_clean() {
    step "clean" "清理实验临时产物"
    echo "本实验只读权重、无落盘产物，无需清理。"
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

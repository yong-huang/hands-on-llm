#!/usr/bin/env bash
# =============================================================================
# load_resources.sh — hands-on-llm 全系列公共环境脚本（被各实验的 .sh source）
#
# 解决 LLM 推理实验最普遍的三类环境阻塞：
#   1. Python 环境分散：统一解析到 conda env `llmlab`（不存在则懒创建）；
#   2. huggingface.co 直连不通（国内网络常态）：自动回落 hf-mirror.com；
#   3. 模型权重下载慢/断点：ModelScope 直连优先，已下载文件秒级跳过。
#
# 用法：在各实验脚本开头 `source "$(dirname "$0")/../scripts/load_resources.sh"`
# =============================================================================
set -euo pipefail

# ---- 路径约定 ---------------------------------------------------------------
export HANDSON_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MODELS_DIR="${MODELS_DIR:-$HOME/models}"          # bf16/GGUF 权重放这里，不进 git
export HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"  # MLX 量化版走 HF 缓存
mkdir -p "$MODELS_DIR"

# ---- Python 解析：uv venv llmlab 优先，conda env 次之，最后回退 python3 -------
# 本系列实测：conda.anaconda.org 直连不稳（HTTP 000），故首选 uv 独立环境
llm_python() {
    local uv_py="$HOME/venvs/llmlab/bin/python"
    local conda_py="$HOME/anaconda3/envs/llmlab/bin/python"
    if [[ -x "$uv_py" ]]; then
        echo "$uv_py"
    elif [[ -x "$conda_py" ]]; then
        echo "$conda_py"
    else
        echo "python3"
    fi
}

# ---- 懒创建 llmlab 环境（uv 优先；已存在则只补装缺失包）------------------------
ensure_llmlab_env() {
    local env_py
    env_py="$(llm_python)"
    if [[ "$env_py" != "python3" && -x "$env_py" ]]; then
        if "$env_py" -c "import mlx_lm, modelscope, huggingface_hub" 2>/dev/null; then
            echo "$env_py"
            return 0
        fi
    elif ! command -v uv >/dev/null 2>&1 && ! command -v python3 >/dev/null 2>&1; then
        echo "[load_resources] 错误：找不到 uv 与 python3，无法创建环境" >&2
        return 1
    fi
    echo "[load_resources] 创建 llmlab 环境（python 3.12，隔离环境不动系统包）..." >&2
    if command -v uv >/dev/null 2>&1; then
        uv venv "$HOME/venvs/llmlab" --python 3.12 >&2 || return 1
        env_py="$HOME/venvs/llmlab/bin/python"
    else
        python3 -m venv "$HOME/venvs/llmlab" >&2 || return 1
        env_py="$HOME/venvs/llmlab/bin/python"
    fi
    # 按需补包：mlx-lm 是全系列主力，modelscope/huggingface_hub 负责下载
    # 预期失败：若 pypi 也不可达，这里会失败——换源或挂代理后重跑
    "$env_py" -m ensurepip --upgrade >/dev/null 2>&1 || true
    if ! "$env_py" -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple \
            mlx-lm modelscope "huggingface_hub[cli]" openai pyyaml "transformers>=4.51,<5" >&2; then
        echo "[load_resources] 错误：依赖安装失败（检查网络或手动执行上面的 pip 命令）" >&2
        return 1
    fi
    echo "$env_py"
}

# ---- 网络对抗：huggingface.co 不通时切 hf-mirror ------------------------------
ensure_hf_endpoint() {
    if [[ -z "${HF_ENDPOINT:-}" ]]; then
        if curl -sI --max-time 5 https://huggingface.co >/dev/null 2>&1; then
            export HF_ENDPOINT="https://huggingface.co"
        else
            echo "[load_resources] huggingface.co 不可达，使用镜像 hf-mirror.com"
            export HF_ENDPOINT="https://hf-mirror.com"
        fi
    fi
}

# ---- ModelScope 权重：目标目录完整则跳过，否则用官方 CLI 断点续传 ---------------
# 用法：ensure_modelscope_model "Qwen/Qwen3-4B-Instruct-2507"
ensure_modelscope_model() {
    local repo="$1"
    local name="${repo##*/}"
    local dest="$MODELS_DIR/$name"
    # 完整性判据：config.json + 全部 safetensors 分片都在
    if [[ -f "$dest/config.json" ]] && compgen -G "$dest/model*.safetensors" >/dev/null; then
        echo "[load_resources] $repo 已存在于 ${dest}，跳过下载" >&2
        echo "$dest"
        return 0
    fi
    local env_py
    env_py="$(ensure_llmlab_env)"
    # modelscope ≥1.35 移除了 __main__ 入口，`python -m modelscope` 会报错；
    # 优先用 venv 里的 modelscope 命令行，不存在（老版本）再回退 python -m
    local env_bin
    env_bin="$(dirname "$env_py")"
    if [[ -x "$env_bin/modelscope" ]]; then
        "$env_bin/modelscope" download --model "$repo" --local_dir "$dest"
    else
        "$env_py" -m modelscope download --model "$repo" --local_dir "$dest"
    fi
    echo "$dest"
}

# ---- HF 权重（MLX 量化版）：本地目录完整则跳过，否则 hf-mirror 直链续传 ----------
# 用法：ensure_mlx_model "Qwen3-4B-Instruct-2507-4bit"
# 产物：$MODELS_DIR/mlx/<名字>/（mlx_lm.load 可直接吃目录路径，比 HF 缓存透明）
ensure_mlx_model() {
    local short="$1"
    local dest="$MODELS_DIR/mlx/$short"
    if compgen -G "$dest/*.safetensors" >/dev/null && [[ -f "$dest/config.json" ]]; then
        echo "[load_resources] mlx-community/$short 已存在于 ${dest}，跳过下载" >&2
        echo "$dest"
        return 0
    fi
    mkdir -p "$dest"
    local base="https://hf-mirror.com/mlx-community/$short/resolve/main"
    # 探测 huggingface.co 直连可用则优先官方源
    ensure_hf_endpoint
    if [[ "$HF_ENDPOINT" == "https://huggingface.co" ]]; then
        base="https://huggingface.co/mlx-community/$short/resolve/main"
    fi
    local f files
    # 注意：macOS 自带 bash 3.2 没有 mapfile，用 while-read 保证兼容
    files=$(curl -fsSL --max-time 15 "https://hf-mirror.com/api/models/mlx-community/$short" \
        | python3 -c "import json,sys; skip={'.gitattributes','README.md'}; [print(s['rfilename']) for s in json.load(sys.stdin).get('siblings',[]) if s['rfilename'] not in skip]")
    while IFS= read -r f; do
        [ -z "$f" ] && continue
        # -C - 断点续传：中断重跑只补缺的字节
        curl -fsL --retry 3 --retry-delay 3 -C - -o "$dest/$f" "$base/$f" \
            || { echo "[load_resources] 错误：$f 下载失败，重跑本命令可续传" >&2; return 1; }
    done <<< "$files"
    echo "$dest"
}

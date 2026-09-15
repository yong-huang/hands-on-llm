#!/usr/bin/env bash
# =============================================================================
# 01 · 硬件定档与工具链 —— 探明你这台 Mac 能跑什么模型，并把推理栈装好
#
# 用法：./hw_tier.sh [apply|observe|clean|all]   （默认 all）
#   apply   探测硬件 → 对照 configs/tier_matrix.yaml 定档 → 写 profile.txt → 装环境
#   observe 打印推理栈各层版本，确认 MLX 认到 Metal GPU
#   clean   删除 profile.txt，回到实验前状态
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
# 公共脚本：解析 Python 环境 / 网络回落 / 模型下载（全系列共用）
source ../../scripts/load_resources.sh

PROFILE="profile.txt"
step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "探测硬件：芯片 / 统一内存 / 磁盘 / 系统"
    local chip mem_bytes mem_gb cores os_ver disk_gb py_ver
    chip=$(sysctl -n machdep.cpu.brand_string)
    mem_bytes=$(sysctl -n hw.memsize)
    mem_gb=$(( mem_bytes / 1024 / 1024 / 1024 ))
    cores=$(sysctl -n hw.ncpu)
    os_ver=$(sw_vers -productVersion)
    disk_gb=$(df -g / | awk 'NR==2{print $4}')
    py_ver=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
    echo "芯片       : $chip"
    echo "统一内存   : ${mem_gb}GB   ← Mac 跑 LLM 的唯一硬约束（CPU/GPU 共享）"
    echo "CPU 核心数 : $cores"
    echo "磁盘可用   : ${disk_gb}GB（权重文件放得下才有得聊）"
    echo "macOS      : $os_ver    系统 Python: $py_ver"

    step "apply" "对照 configs/tier_matrix.yaml 定档"
    # 用基础 Python 读声明式档位表（base 环境自带 pyyaml，不依赖 llmlab 环境）
    local tier_line tier_name conclusion models
    tier_line=$(python3 - "$mem_gb" <<'PY'
import sys, yaml
mem = int(sys.argv[1])
rows = yaml.safe_load(open("configs/tier_matrix.yaml"))["tiers"]
fit = [r for r in rows if mem >= r["min_mem_gb"]]
r = fit[-1] if fit else rows[0]
print(f'{r["tier"]}|{r["conclusion"]}|{r["models"]}')
PY
)
    IFS='|' read -r tier_name conclusion models <<< "$tier_line"
    echo "定档结果   : $tier_name"
    echo "结论       : $conclusion"
    echo "推荐模型   : $models"

    step "apply" "写入 ${PROFILE}（本实验的产出物）"
    cat > "$PROFILE" <<EOF
# 机器档位档案（由 hw_tier.sh 生成于 $(date '+%F %T')）
chip        = $chip
memory_gb   = $mem_gb
cpu_cores   = $cores
disk_free_gb= $disk_gb
macos       = $os_ver
tier        = $tier_name
conclusion  = $conclusion
models      = $models
EOF
    cat "$PROFILE"

    step "apply" "确保 llmlab 独立 Python 环境与推理栈依赖就绪"
    # 幂等：环境已存在则只补装缺失包（首次执行约几分钟）
    local env_py
    env_py=$(ensure_llmlab_env)
    echo "实验用 Python: $env_py"
}

do_observe() {
    step "observe" "推理栈各层：CLI 工具 → 服务 → Python 运行时 → GPU 后端"
    echo "[看什么] llama.cpp 的 llama-server —— GGUF 路线的 OpenAI 兼容服务端（实验 05-10 主角）"
    if command -v llama-server >/dev/null 2>&1; then
        llama-server --version 2>&1 | head -1
    else
        echo "未安装（brew install llama.cpp）——实验 05 前装好即可"
    fi
    echo
    echo "[看什么] ollama —— 模型管理器 + API 服务（实验 02 用它跑第二路线）"
    if command -v ollama >/dev/null 2>&1; then
        ollama --version 2>&1
        echo "[看什么] ollama 后台服务是否在跑（:11434）"
        # 预期失败：服务可能没启动，这不是实验失败，标注替代路径即可
        curl -s --max-time 3 localhost:11434/api/version \
            || echo "服务未运行：brew services start ollama 可启动（不影响 MLX 路线实验）"
    else
        echo "未安装（brew install ollama）——实验 02 前装好即可"
    fi
    echo
    local env_py
    env_py=$(llm_python)
    echo "[看什么] MLX 后端是否认到 Metal GPU —— 输出 Device(gpu, 0) 才算数"
    "$env_py" -c "import mlx.core as mx; print('mlx device:', mx.default_device())"
    echo
    echo "[看什么] Python 推理栈版本清单（后续实验的对照组基准）"
    "$env_py" - <<'PY'
import mlx.core as mx, mlx_lm, transformers
print("mlx        :", mx.__version__ if hasattr(mx, "__version__") else "ok")
print("mlx_lm     :", mlx_lm.__version__)
print("transformers:", transformers.__version__)
try:
    import llama_cpp
    print("llama_cpp  :", llama_cpp.__version__)
except ImportError:
    # 预期可选：python 绑定不是硬依赖，CLI（llama-server）已覆盖实验 5-10
    print("llama_cpp  : 未安装（可选，CLI 已够后续实验使用）")
PY
}

do_clean() {
    step "clean" "删除 ${PROFILE}，回到实验前状态"
    rm -f "$PROFILE"
    echo "已删除 ${PROFILE}。"
    echo "注：~/venvs/llmlab 独立环境是全系列共用的，默认保留；"
    echo "    如确要删除：rm -rf ~/venvs/llmlab"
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

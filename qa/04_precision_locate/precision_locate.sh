#!/usr/bin/env bash
# =============================================================================
# 04 · 精度异常定位 —— 模型输出不对时，怎么一步步定位到具体的层和算子
#
# 被测实现是 engine 线自研的 minivll（手写 Qwen3 前向），参考实现是 HF transformers
# 的 eager 路径，两边都跑 CPU fp32、logits 逐位相同，基线干净。
# 脚本往 minivll 里植入 5 个缺陷（monkeypatch / 源码级变异，不改原文件），逐个走完
# 「模型级现象 → 逐层对拍 → 二分找首发散层 → 层内定位子模块 → 根因确认 → 修复 → 回归」。
#
# 用法：./precision_locate.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 llmlab venv、transformers、minivll 可导入、0.6B 权重就位
#   observe 跑 5 个缺陷的定位演练（约 15 秒）→ 报告 results/stackqa_04_precision_locate_card.md
#   clean   清 tmp/
# 任一缺陷没定位到预期位置、修复后没回到基线、或基线本身不干净 → 非零退出。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA="$(cd .. && pwd)"
REPORT="$HANDSON_ROOT/results/stackqa_04_precision_locate_card.md"
MODEL_DIR="$MODELS_DIR/Qwen3-0.6B"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "校验运行环境（llmlab venv + transformers + minivll）"
    local env_py
    env_py="$(ensure_llmlab_env)"
    PYTHONPATH="$QA:$HANDSON_ROOT/engine" "$env_py" -c "import transformers, yaml, minivll.model, framework.layer_probe" 2>/dev/null || {
        echo "错误：缺 transformers / pyyaml，或 engine/minivll 不可导入" >&2; exit 1; }
    [[ -d "$MODEL_DIR" ]] || { echo "错误：缺少权重目录 ${MODEL_DIR}（inference 线实验 02 的产物）" >&2; exit 1; }
    PYTHONPATH="$QA:$HANDSON_ROOT/engine" "$env_py" - <<'PY'
import platform, torch, transformers
print(f"Python {platform.python_version()} | torch {torch.__version__} | transformers {transformers.__version__} | 设备 cpu（fp32，两边逐位对齐）")
PY
}

do_observe() {
    step "observe" "植入 5 个缺陷并逐个定位：现象 → 首发散层 → 子模块 → 根因 → 修复 → 回归"
    echo "[看什么] 每个缺陷的「首发散」行是否命中预期位置；layer_lowprec 与 quant_scale 在模型级看不出来（argmax 100%、贪心一致），只有逐层对拍抓得到"
    mkdir -p "$TMP"
    local env_py rc
    env_py="$(llm_python)"
    set +e
    PYTHONPATH="$QA:$HANDSON_ROOT/engine" "$env_py" locate.py configs/precision_locate.yaml --tmp "$TMP" 2>&1 \
        | { grep -v -E "^USDT|Loading weights|UserWarning|warnings.warn|tensor.detach|^\s+direct = " || true; }
    rc="${PIPESTATUS[0]}"
    set -e
    [[ "${rc}" -eq 0 ]] || { echo "定位演练未全部通过（exit=${rc}）" >&2; exit "${rc}"; }
    echo
    echo "完整报告: ${REPORT}"
}

do_clean() {
    step "clean" "清理 tmp/"
    rm -rf "$TMP"
    echo "已清理 ${TMP}/（${REPORT} 保留：它是对照组证据）"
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

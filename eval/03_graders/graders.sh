#!/usr/bin/env bash
# =============================================================================
# 03 · 判分器与「尺子的尺子」—— 模型输出的文本 → 结构化判定
#
# 判分器错一题比模型错一题更伤（错误判分会污染后续所有实验的分数），所以本实验
# 有两段独立验收：
#   第一段  判分器单元测试：83 用例（变体抽取 / 拒答 / 空输出 / 反例防误伤）全绿
#   第二段  真实输出判分：3 个模型 × 10 题（C-Eval 5 + GSM8K 5）= 30 条温度 0 输出，
#           逐条判分落明细；随后逐条复核判分器的抽取与判定（一致率 ≥ 28/30 才放行）
#
# 用法：./graders.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 venv / pytest / 前置实验产物（eval/02 题库必须已就位）
#   observe 单测 → 真实输出判分（约 3-5 分钟）→ 提示人工逐条复核 → 数据卡
#           results/eval_03_graders_card.md
#   clean   清 tmp/；数据卡保留
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA_ROOT="$HANDSON_ROOT/qa"
REPORT="$HANDSON_ROOT/results/eval_03_graders_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "校验环境：venv / pytest / 前置题库"
    local env_py
    env_py="$(ensure_llmlab_env)"
    if ! "$env_py" -c "import pytest" 2>/dev/null; then
        step "apply" "补装 pytest（tuna 源）"
        uv pip install --python "$env_py" -i https://pypi.tuna.tsinghua.edu.cn/simple pytest
    fi
    "$env_py" -c "import pytest, httpx, yaml" || { echo "错误：缺 pytest / httpx / pyyaml" >&2; exit 1; }
    [[ -f ../02_dataset_audit/data/ceval.jsonl && -f ../02_dataset_audit/data/gsm8k.jsonl ]] || {
        echo "错误：缺 eval/02 题库（先跑 eval/02_dataset_audit）" >&2; exit 1; }
    PYTHONPATH="$HANDSON_ROOT/engine" "$env_py" -c "import minivll.api_server" 2>/dev/null || true
    echo "pytest 就绪；eval/02 题库在位（ceval + gsm8k 各 200 条）"
}

do_observe() {
    local env_py
    env_py="$(llm_python)"
    step "observe" "第一段：判分器单元测试（尺子的尺子先过考卷）"
    local pytest_line
    pytest_line="$("$env_py" -m pytest -q test_graders.py 2>&1 | tail -1)"
    echo "$pytest_line"
    [[ "$pytest_line" == *" passed"* ]] || { echo "错误：单测未全过" >&2; exit 1; }

    step "observe" "第二段：3 模型 × 10 题的真实输出判分"
    echo "[看什么] NO_ANSWER / REFUSED 是要单独盯的指标：模型答了但判分器抽不出，是尺子的问题"
    mkdir -p "$TMP"
    set +e
    PYTHONPATH="$QA_ROOT:$HANDSON_ROOT/engine" "$env_py" -u spot_check.py \
        --tmp "$TMP" --pytest-line "$pytest_line" 2>&1 | grep -vE '^\s*[0-9]+%\|' || true
    set -e
    [[ -f "$TMP/spot_check.json" ]] || { echo "错误：抽检明细未生成" >&2; exit 1; }

    step "observe" "第三段：逐条人工复核（一致率 ≥ 28/30 才放行）"
    echo "打开 $TMP/spot_check.json 与数据卡明细表，逐条核对：抽取是否成立、判定是否该如此。"
    echo "复核完成后把结果写入 $TMP/review.json（{\"agree\": N, \"total\": 30, \"detail\": \"…\"}），"
    echo "再执行：PYTHONPATH=$QA_ROOT $env_py spot_check.py --with-review $TMP/review.json --pytest-line '$pytest_line'"
    echo "（数据卡当前为待复核版本，明细表已可核对）"
    echo "完整数据卡: $REPORT"
}

do_clean() {
    step "clean" "清理 tmp/；数据卡保留"
    rm -rf "$TMP"
    echo "已清理 ${TMP}/（${REPORT} 保留）"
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

#!/usr/bin/env bash
# =============================================================================
# 02 · Tokenizer —— BPE 原理与 Qwen 分词器：一条语料的两种命运
#
# 用法：./tokenizer_bpe.sh [apply|observe|clean|all]   （默认 all）
#   apply   自训 byte-level BPE（1MB 合成语料）→ 全语料 roundtrip →
#           薄封装 vs AutoTokenizer 100 条 → chat template 6 例矩阵 → 报告落盘
#   observe 从已存合并表快速抽查 + 打印报告要点（秒级，不重训）
#   clean   删除合并表/语料样本与报告，回到实验前状态
#
# 产出模块：engine/minivll/tokenizer.py（MiniBPE 教学版 + QwenTokenizer 薄封装，
# 后续生成循环、API 服务全部经由这里拿 token）。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

MODEL_REPO="Qwen/Qwen3-0.6B"
ART_DIR="$HANDSON_ROOT/engine/02_tokenizer_bpe/artifacts"
REPORT="$HANDSON_ROOT/results/engine_02_tokenizer_card.md"
export PYTHONPATH="$HANDSON_ROOT/engine${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "确保 $MODEL_REPO 就位（薄封装的加载对象）"
    local model_dir env_py
    model_dir=$(ensure_modelscope_model "$MODEL_REPO")
    env_py=$(llm_python)

    step "apply" "三项验收：BPE roundtrip / 封装一致性 / chat template 矩阵"
    "$env_py" tokenizer_lab.py "$model_dir" --artifacts "$ART_DIR" --out "$REPORT" \
        | tail -8

    step "apply" "产出物归档"
    echo "实验报告: $REPORT"
    echo "合并表等: $ART_DIR/"
}

do_observe() {
    step "observe" "从已存合并表快速抽查（不重训）"
    local model_dir env_py
    model_dir="$MODELS_DIR/${MODEL_REPO##*/}"
    env_py=$(llm_python)
    "$env_py" tokenizer_lab.py "$model_dir" --artifacts "$ART_DIR" --out /dev/null --quick \
        | tail -6

    step "observe" "报告要点"
    if [[ -f "$REPORT" ]]; then
        grep -E "^- |^结论" "$REPORT" | head -12
    else
        echo "（尚无报告，先跑 ./tokenizer_bpe.sh apply）"
    fi
}

do_clean() {
    step "clean" "删除合并表/语料样本与报告"
    rm -rf "$ART_DIR"
    rm -f "$REPORT"
    echo "已删除 $ART_DIR/ 与 $(basename "$REPORT")"
    echo "注：~/models/Qwen3-0.6B 保留（全系列共用）；minivll/tokenizer.py 是引擎模块，不删"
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

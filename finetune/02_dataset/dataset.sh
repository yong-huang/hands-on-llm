#!/usr/bin/env bash
# =============================================================================
# 02 · 领域数据集构造 —— Godot 问答 120 条：清洗、质检、切分
#
# 用法：./dataset.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验原始语料文件（godot_raw_qa.py）可加载且条数达标
#   observe 清洗/去重/长度过滤 → 质检报告 → 切分 train/valid/test
#   clean   删除生成的 data/ 与 tmp/（原始语料保留）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
DATA_DIR="data"
MIN_TOTAL=120

do_apply() {
    step "apply" "校验原始语料（Godot 问答，验收线 ≥${MIN_TOTAL} 条）"
    local n
    n=$(python3 -c "from godot_raw_qa import PAIRS; print(len(PAIRS))")
    echo "原始语料：${n} 条"
    [[ $n -ge $MIN_TOTAL ]] || { echo "错误：不足 ${MIN_TOTAL} 条" >&2; exit 1; }
}

do_observe() {
    local env_py
    env_py="$(ensure_llmlab_env)"
    rm -rf "$DATA_DIR"

    step "observe" "清洗 → 去重 → 长度过滤 → 格式校验 → 切分"
    echo "[看什么] 去重率与淘汰量；长度分布；三段式格式校验；切分结果"
    "$env_py" demo_clean_split.py "$DATA_DIR" configs/dataset_rules.yaml
    echo
    echo "[验收] 有效数据 ≥120-30 条、验证集 20 条、三份 JSONL 就绪："
    wc -l "$DATA_DIR"/*.jsonl
}

do_clean() {
    step "clean" "删除生成数据（原始语料 godot_raw_qa.py 保留）"
    rm -rf "$DATA_DIR"
    echo "注意：实验 03 依赖 data/ 目录，删除后需重跑本实验。"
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

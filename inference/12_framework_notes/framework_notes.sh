#!/usr/bin/env bash
# =============================================================================
# 12 · 推理框架横向选型笔记 —— 文档实验：用收集器把实测数据汇进选型矩阵
#
# 用法：./framework_notes.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 results/ 里各卡是否齐全（缺卡如实列出）
#   observe 运行收集器 → results/framework_archive_appendix.md
#   clean   清 tmp/
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

do_apply() {
    step "apply" "校验前序实验的数据卡是否齐全"
    local missing=0 card path
    for card in $(python3 -c "
import yaml, json
print(json.dumps(yaml.safe_load(open('configs/frameworks.yaml'))['collect']['cards']))" \
    | python3 -c "import sys,json;[print(x['path']) for x in json.load(sys.stdin)]"); do
        path="$HANDSON_ROOT/$card"
        if [[ -f "$path" ]]; then
            echo "✓ $card"
        else
            echo "✗ 缺失 ${card}（对应实验尚未跑或被清理）"
            missing=1
        fi
    done
    [[ $missing -eq 0 ]] || echo "提示：缺卡只影响附录完整性，不阻塞选型笔记撰写"
}

do_observe() {
    local env_py out
    env_py="$(ensure_llmlab_env)"
    out="$HANDSON_ROOT/results/framework_archive_appendix.md"

    step "observe" "收集实测卡 → 选型附录"
    "$env_py" demo_collect.py configs/frameworks.yaml "$HANDSON_ROOT" "$out"
    echo
    tail -6 "$out"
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

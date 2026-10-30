#!/usr/bin/env bash
# =============================================================================
# 04 · 虚拟 API Key 与鉴权
#
# 用法：./key_auth.sh [apply|observe|clean|all]   （默认 all）
#   apply   起供应商 → lab 自含（CLI 造 key → 注册表+鉴权网关 → 五断言）→ 报告落盘
#   observe CLI key 管理演示 + 401/200 对照（lab 复用，不再重复起停）
#   clean   删除验收报告与 keys.db（key 明文本就不落盘，db 可随时重建）
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_04_keys_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "供应商就位（鉴权实验只打网关，网关按注册表找上游）"
    (cd ../02_providers_translate && ./providers.sh start all)

    step "apply" "验收 ①②③④：认证矩阵 / 轮换 / 哈希落库 / * 白名单"
    "$(llm_python)" auth_lab.py --out "$REPORT" | tail -16
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "CLI key 管理演示（list 输出只露哈希前 8 位）"
    "$(llm_python)" -m minigw.cli --db keys.db list || true
    echo "       （明文 key 只在 create/rotate 打印一次，终端历史是唯一副本）"
}

do_clean() {
    step "clean" "删除验收报告与 keys.db"
    rm -f "$REPORT" keys.db
    echo "已删除 $(basename "$REPORT") 与 keys.db"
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

#!/usr/bin/env bash
# =============================================================================
# 15 · 语义缓存与 embeddings 路由
#
# 用法：./semantic_cache.sh [apply|observe|clean|all]   （默认 all）
#   apply   阈值标定（本机 bge-m3）→ 语义网关 → 四断言 → 报告落盘
#   observe /internal/semcache 命中统计现场
#   clean   删除验收报告与 keys.db
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_15_semantic_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③④：阈值标定 / 改写命中 / 无误命中 / 嵌入延迟"
    "$(llm_python)" semantic_cache_lab.py --out "$REPORT" | tail -9
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "语义缓存命中统计现场"
    local env_py
    env_py=$(llm_python)
    "$env_py" -m minigw.mock_provider --port 18090 > /tmp/minigw_15_mock.log 2>&1 &
    local mock_pid=$!
    "$env_py" -m minigw.proxy --port 8000 --registry ../05_mock_and_baseline/configs/models.yaml \
        --cache-exact --semantic-cache > /tmp/minigw_15.log 2>&1 &
    local gw_pid=$!
    trap 'kill ${gw_pid:-} ${mock_pid:-} 2>/dev/null || true' EXIT
    sleep 3
    echo "--- 同义问句各一发（第一发 miss 写入，第二发 semantic-hit）---"
    for q in "什么是负载均衡" "负载均衡的定义是什么"; do
        curl -s -o /dev/null -w "%{http_code} " http://127.0.0.1:8000/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d "{\"model\":\"mock-model\",\"temperature\":0,\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"$q\"}]}"
    done; echo
    curl -s http://127.0.0.1:8000/internal/semcache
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

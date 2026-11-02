#!/usr/bin/env bash
# =============================================================================
# 24 · 多实例高可用（Redis 共享状态）
#
# 用法：./multi_instance.sh [apply|observe|clean|all]   （默认 all）
#   apply   起 Redis + mock + 双网关 → 三断言 → 报告落盘
#   observe 双实例现场（端口、健康、Redis 键）
#   clean   删除验收报告与 keys.db
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/gateway_24_redis_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "验收 ①②③：Redis 限流 / 缓存共享 / kill 接管"
    "$(llm_python)" multi_instance_lab.py --out "$REPORT" | tail -8
    echo "验收报告: $REPORT"
}

do_observe() {
    step "observe" "双实例 + Redis 键现场"
    local env_py
    env_py=$(llm_python)
    "$env_py" -m minigw.mock_provider --port 18090 > /tmp/minigw_24_mock.log 2>&1 &
    local mock_pid=$!
    "$env_py" -m minigw.proxy --port 8000 --registry ../05_mock_and_baseline/configs/models.yaml \
        --keys-db keys.db --redis-url redis://127.0.0.1:6379/0 > /tmp/minigw_24_gw1.log 2>&1 &
    local gw1_pid=$!
    "$env_py" -m minigw.proxy --port 8001 --registry ../05_mock_and_baseline/configs/models.yaml \
        --keys-db keys.db --redis-url redis://127.0.0.1:6379/0 > /tmp/minigw_24_gw2.log 2>&1 &
    local gw2_pid=$!
    trap 'kill ${gw1_pid:-} ${gw2_pid:-} ${mock_pid:-} 2>/dev/null || true' EXIT
    sleep 3
    echo "--- 网关 :8000 ---"; curl -s http://127.0.0.1:8000/health | head -c 100; echo
    echo "--- 网关 :8001 ---"; curl -s http://127.0.0.1:8001/health | head -c 100; echo
    echo "--- Redis 限流键 ---"
    redis-cli keys 'rl:*' 2>/dev/null | head -5
    echo "--- Redis 缓存键 ---"
    redis-cli keys 'cache:*' 2>/dev/null | head -5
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

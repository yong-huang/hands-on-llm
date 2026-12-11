#!/usr/bin/env bash
# =============================================================================
# 01 · 评测对象目录 —— 6 模型家族 × 3 引擎，16 格被测矩阵的统一注册与探针
#
# 「评测谁」先于「怎么评」：本实验把 eval 线的全部被测对象（mlx_lm.server /
# llama-server / minivll 三种引擎上的 16 个模型×精度格）声明进一份注册表，
# 逐格探活并验证温度 0 的确定性（同 prompt 双问逐字一致）——这是后续所有
# 评测实验分数可复现的前提。
#
# 用法：./model_inventory.sh [list|apply|observe|clean|all]   （默认 all）
#   list    只打印注册表（16 格一览），不起任何服务
#   apply   校验环境：llmlab venv、三种引擎、全部权重在盘、端口空闲
#   observe 逐格探查（就绪耗时 + 温度 0 双问逐字比对）→ 数据卡
#           results/eval_01_inventory_card.md
#   clean   清 tmp/（服务日志与 JSON 摘要），兜底收掉残留服务进程
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA_ROOT="$HANDSON_ROOT/qa"
REPORT="$HANDSON_ROOT/results/eval_01_inventory_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_list() {
    step "list" "被测对象注册表（只读，不起服务）"
    "$(llm_python)" inventory_probe.py --config configs/models.yaml --card "$REPORT" \
        --json "$TMP/inventory.json" --list
}

do_apply() {
    step "apply" "校验运行环境：venv / 三种引擎 / 权重在盘 / 端口空闲"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import httpx, yaml, mlx_lm, torch" 2>/dev/null || {
        echo "错误：缺 httpx / pyyaml / mlx-lm / torch" >&2; exit 1; }
    command -v llama-server >/dev/null || { echo "错误：缺 llama-server（brew install llama.cpp）" >&2; exit 1; }
    PYTHONPATH="$HANDSON_ROOT/engine" "$env_py" -c "import minivll.api_server" 2>/dev/null || {
        echo "错误：engine/minivll 不可导入" >&2; exit 1; }
    "$env_py" - <<'PY'
from pathlib import Path
import yaml, sys
cells = yaml.safe_load(Path("configs/models.yaml").read_text())["cells"]
missing = [c["id"] for c in cells if not Path(c["path"]).expanduser().exists()]
sys.exit(f"缺权重: {missing}" if missing else print(f"16 格权重全部在盘（{len(cells)} 格）"))
PY
    for port in 8321 8322 8323; do
        lsof -i ":$port" -sTCP:LISTEN >/dev/null 2>&1 && { echo "错误：端口 $port 被占用" >&2; exit 1; }
    done
    echo "引擎就绪：mlx_lm.server / llama-server / minivll；端口 8321-8323 空闲"
}

do_observe() {
    step "observe" "逐格探查：注册 → 就绪 → 温度 0 双问逐字比对"
    echo "[看什么] 每格 READY 需两条同时成立：服务就绪、两次输出逐字一致；"
    echo "         minivll 对 GLM/Qwen2 架构应按预期 UNSUPPORTED（加载即拒，不带病运行）"
    mkdir -p "$TMP"
    do_list
    echo
    local env_py rc
    env_py="$(llm_python)"
    set +e
    PYTHONPATH="$QA_ROOT:$HANDSON_ROOT/engine" "$env_py" -u inventory_probe.py \
        --config configs/models.yaml --card "$REPORT" --json "$TMP/inventory.json" \
        --tmp "$TMP" > "$TMP/probe.log" 2>&1
    rc=$?
    set -e
    grep -v "^USDT" "$TMP/probe.log" || true
    step "observe" "注册表总表（数据卡第二节）"
    sed -n '/^## 二/,/^## 三/p' "$REPORT" | sed '$d'
    echo "完整数据卡: $REPORT"
    [[ "${rc}" -eq 0 ]] || { echo "有断言失败（exit=${rc}），见上方 ❌ 行" >&2; exit "${rc}"; }
}

do_clean() {
    step "clean" "清理 tmp/，兜底收掉残留的服务进程"
    # 探查脚本用 finally 收进程；被 Ctrl-C 打断时才会残留，按监听端口兜底
    local pids
    pids="$(lsof -ti :8321 :8322 :8323 -sTCP:LISTEN 2>/dev/null || true)"
    if [[ -n "$pids" ]]; then
        echo "$pids" | xargs kill 2>/dev/null && echo "已收掉残留服务：pid $pids"
    fi
    rm -rf "$TMP"
    echo "已清理 ${TMP}/（${REPORT} 保留：它是后续实验引用的被测矩阵证据）"
}

main() {
    local target="${1:-all}"
    case "${target}" in
        list)    do_list ;;
        apply)   do_apply ;;
        observe) do_observe ;;
        clean)   do_clean ;;
        all)     do_apply; do_observe ;;
        *) echo "可用: list | apply | observe | clean | all" >&2; exit 1 ;;
    esac
}

main "$@"

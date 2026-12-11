#!/usr/bin/env bash
# =============================================================================
# 02 · 题库地基 —— 三套公开题库（GSM8K / MMLU / C-Eval）的获取、抽样与体检
#
# 「评测的题从哪来、抽多少、凭什么说它干净」：本实验经 hf-mirror 拉三套公开题库，
# 各抽 200 条归一化成本地 jsonl（统一 schema，后续判分器与跑分引擎只认它），
# 对题库做体检（字段完整 / 答案合法 / 重复 / 超长 / 答案分布），最后断网复验——
# 离线重载缓存 + 同 seed 重抽样必须逐条一致，证明题库是一次性成本、随时可还原。
#
# 用法：./dataset_audit.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 venv 与 datasets 库（缺则 tuna 源补装）、hf-mirror 可达性
#   observe 拉取 + 抽样 + 体检 + 离线复验（约 5-8 分钟）→ 体检卡
#           results/eval_02_dataset_card.md；题库落 data/*.jsonl（入库）
#   clean   清 tmp/（进度日志与 JSON 摘要）；data/ 与数据卡保留
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

REPORT="$HANDSON_ROOT/results/eval_02_dataset_card.md"
TMP="tmp"

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "校验运行环境：venv / datasets 库 / hf-mirror 可达"
    local env_py
    env_py="$(ensure_llmlab_env)"
    if ! "$env_py" -c "import datasets" 2>/dev/null; then
        step "apply" "补装 datasets（tuna 源）"
        uv pip install --python "$env_py" -i https://pypi.tuna.tsinghua.edu.cn/simple datasets
    fi
    "$env_py" -c "import datasets, yaml" || { echo "错误：缺 datasets / pyyaml" >&2; exit 1; }
    "$env_py" -c "import datasets as d; print('datasets', d.__version__)"
    local code
    code="$("$env_py" - <<'PY'
import urllib.request, time
# hf-mirror 首连易断（RemoteDisconnected）：探活也要重试，单次请求会误报
for i in range(3):
    try:
        urllib.request.urlopen("https://hf-mirror.com/api/datasets/openai/gsm8k", timeout=15)
        print("ok"); break
    except Exception as e:
        if i == 2:
            print(type(e).__name__)
        time.sleep(2)
PY
)"
    [[ "$code" == "ok" ]] || { echo "错误：hf-mirror 不可达（${code}），检查网络" >&2; exit 1; }
    echo "hf-mirror 可达，datasets 库就绪"
}

do_observe() {
    step "observe" "拉取 → 抽样 → 体检 → 离线复验"
    echo "[看什么] 每套题库的体检指标；离线复验是本实验的硬断言——"
    echo "         题库必须是一次性成本：断网 + 同 seed 能还原同一份 200 题"
    local env_py rc
    env_py="$(llm_python)"
    set +e
    "$env_py" -u dataset_audit.py --config configs/datasets.yaml --card "$REPORT" \
        --json "$TMP/audit.json" --data-dir data --tmp "$TMP" 2>&1 \
        | grep -vE "^(Downloading|Generating|Map|Filter)?[: ]*[0-9]+%\|" || true
    # 管道会吞退出码：以数据卡与 offline.json 为准重新判定
    [[ -f "$TMP/offline.json" ]] || { echo "错误：离线复验未产生结果（见上方日志）" >&2; exit 1; }
    set -e
    "$env_py" - "$TMP/offline.json" <<'PY'
import json, sys, pathlib
ok = json.loads(pathlib.Path(sys.argv[1]).read_text())["ok"]
print("离线复验:", "通过" if ok else "未通过")
sys.exit(0 if ok else 1)
PY
    step "observe" "体检卡要点"
    sed -n '/^## 二/,/^## 三/p' "$REPORT" | sed '$d'
    echo "完整数据卡: $REPORT"
}

do_clean() {
    step "clean" "清理 tmp/；data/ 与数据卡保留（题库是后续实验的共享资产）"
    rm -rf "$TMP"
    echo "已清理 ${TMP}/；题库在 data/*.jsonl（入库），数据卡在 ${REPORT}"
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

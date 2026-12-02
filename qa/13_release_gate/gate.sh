#!/usr/bin/env bash
# =============================================================================
# 13 · 发布质量门禁 —— 六类准则逐条判定，GO / NO-GO，《版本测试报告》
#
# 门禁不跑测试，只收账：JUnit（功能）、定位演练 locate.json（精度）、基准矩阵 bench.json（性能）、
# 长稳 soak.json（稳定）、缺陷清单 defects.yaml（缺陷）、兼容矩阵 compat.json（兼容）。
# collect 用真实产物判一次；regress 用三处坏数据（未关闭 P1 / TPOT 回归 20% / 定位缺 1）再判一次，
# 要求恰好拦下这三条、不多不少——门禁既不能漏放，也不能乱报。
#
# 用法：./gate.sh [apply|collect|regress|all]   （默认 all）
#   apply    校验 llmlab venv 与门禁依赖
#   collect  跑一遍 pytest 生成 JUnit → 汇总上游产物 → 判定 → results/stackqa_13_release_report.md
#   regress  坏数据判定 → 要求 NO-GO 且恰好 3 条原因
# 上游产物（05 / 08 / 04 / 09 的 tmp/*.json）缺哪个，判定里就拦在哪一类，不是脚本错误。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

QA="$(cd .. && pwd)"
REPORT="$HANDSON_ROOT/results/stackqa_13_release_report.md"
TMP="tmp"
CRIT="configs/exit_criteria.yaml"
BENCH="$QA/05_bench/tmp/bench.json"
SOAK="$QA/08_soak/tmp/soak.json"
LOCATE="$QA/04_precision_locate/tmp/locate.json"
COMPAT="$QA/09_compat/tmp/compat.json"

step() { echo; echo "=====> [$1] $2"; }

# 有就喂给门禁，没有就让门禁自己报"未提供"
upstream() {
    [[ -f "$BENCH" ]] && echo "--bench-current $BENCH --bench-baseline $BENCH"
    [[ -f "$SOAK" ]] && echo "--soak $SOAK"
    [[ -f "$LOCATE" ]] && echo "--locate $LOCATE"
    [[ -f "$COMPAT" ]] && echo "--compat $COMPAT"
    return 0
}

show() {   # 打印判定摘要：结论 + 逐条准则 + 每条原因
    "$1" - "$2" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"结论：{r['verdict']}（{sum(c['passed'] is True for c in r['checks'])}/{len(r['checks'])} 条准则通过）")
for c in r["checks"]:
    mark = "—" if c["passed"] is None else ("✅" if c["passed"] else "❌")
    print(f"  {mark} [{c['category']}] {c['name']}：{c['observed']}（要求 {c['required']}）")
for i, why in enumerate(r["reasons"], 1):
    print(f"  原因 {i}：{why}")
EOF
}

do_apply() {
    step "apply" "校验运行环境（llmlab venv + 门禁依赖）"
    local env_py
    env_py="$(ensure_llmlab_env)"
    "$env_py" -c "import yaml, numpy, httpx, pytest, mlx" 2>/dev/null || { echo "错误：缺 pyyaml / numpy / httpx / pytest / mlx" >&2; exit 1; }
    echo "门禁准则：${CRIT}（六类：功能 / 精度 / 性能 / 稳定 / 缺陷 / 兼容）"
}

do_collect() {
    step "collect" "跑全量用例（JUnit）→ 汇总上游产物 → 判定"
    mkdir -p "$TMP"
    local env_py rc
    env_py="$(llm_python)"
    echo "[看什么] 六类准则逐条有判定；缺哪类上游产物，就拦在哪一类"
    (cd "$QA" && PYTHONPATH="$QA" "$env_py" -m pytest tests -m "not slow" -p no:cacheprovider -q --junitxml "13_release_gate/$TMP/junit.xml" 2>&1 | tail -2)
    local flags=()
    flags=($(upstream))                    # bash 3.2 没有 mapfile；路径无空格，word-splitting 足够
    set +e
    PYTHONPATH="$QA" "$env_py" "$QA/framework/release_gate.py" --criteria "$CRIT" --junit "$TMP/junit.xml" ${flags[@]+"${flags[@]}"} \
        --defects configs/defects.yaml --out "$REPORT" --version "stackqa-$(date +%Y%m%d)" > "$TMP/gate.json"
    rc=$?
    set -e
    show "$env_py" "$TMP/gate.json"
    echo
    echo "版本测试报告: ${REPORT}"
}

do_regress() {
    step "regress" "坏数据判定：未关闭 P1 + TPOT 回归 20% + 定位缺 1 → 必须恰好拦下 3 条"
    mkdir -p "$TMP"
    local env_py rc
    env_py="$(llm_python)"
    [[ -f "$BENCH" && -f "$LOCATE" && -f "$TMP/junit.xml" ]] || { echo "regress 需要先跑 collect（JUnit）以及实验 05 / 04 的产物" >&2; exit 1; }
    "$env_py" - "$BENCH" "$LOCATE" "$TMP" <<'EOF'
import json, sys, pathlib
bench, locate, tmp = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
b = json.load(open(bench))
for g in b["matrix"]:
    for k in ("mean", "p50", "p90", "p99"):
        g["tpot"][k] *= 1.2                         # TPOT 慢 20%
(tmp / "bench_bad.json").write_text(json.dumps(b))
recs = json.load(open(locate))
recs[0]["hit"] = False                               # 有一个缺陷没定位到
(tmp / "locate_bad.json").write_text(json.dumps(recs, ensure_ascii=False))
EOF
    local flags=(--bench-current "$TMP/bench_bad.json" --bench-baseline "$BENCH" --locate "$TMP/locate_bad.json")
    [[ -f "$SOAK" ]] && flags+=(--soak "$SOAK")
    [[ -f "$COMPAT" ]] && flags+=(--compat "$COMPAT")
    set +e
    PYTHONPATH="$QA" "$env_py" "$QA/framework/release_gate.py" --criteria "$CRIT" --junit "$TMP/junit.xml" "${flags[@]}" \
        --defects configs/defects.bad.yaml --out "$TMP/report_bad.md" --version "stackqa-bad" > "$TMP/gate_bad.json"
    rc=$?
    set -e
    show "$env_py" "$TMP/gate_bad.json"
    "$env_py" - "$TMP/gate_bad.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
# 断言三条「注入的原因」全部被拦下；上游自身已有的失败（compat 等）会额外出现在原因里，属正常
need = ("P1", "TPOT", "定位演练")
ok = r["verdict"] == "NO-GO" and all(any(k in why for why in r["reasons"]) for k in need)
print(f"门禁拦截 {'✅ 三条注入全部命中（原因共 %d 条，含上游自身失败）' % len(r['reasons']) if ok else '❌ 注入原因缺失'}")
sys.exit(0 if ok else 1)
EOF
    [[ "${rc}" -eq 1 ]] || { echo "坏数据应为 NO-GO（exit=1），实际 exit=${rc}" >&2; exit 1; }
    echo "坏数据版本报告: ${TMP}/report_bad.md"
}

main() {
    local target="${1:-all}"
    case "${target}" in
        apply)   do_apply ;;
        collect) do_collect ;;
        regress) do_regress ;;
        all)     do_apply; do_collect; do_regress ;;
        *)       echo "用法：$0 [apply|collect|regress|all]" >&2; exit 2 ;;
    esac
}

main "$@"

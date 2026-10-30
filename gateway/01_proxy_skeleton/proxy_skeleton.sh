#!/usr/bin/env bash
# =============================================================================
# 01 · 反向代理骨架——透传与 SSE 流式转发
#
# 用法：./proxy_skeleton.sh [apply|observe|clean|all]   （默认 all）
#   apply   起网关(:8000) → 验收①②③（lab 脚本）→ k6 附加延迟④ → 报告落盘 → 网关退出
#   observe 起网关 + curl 冒烟（非流式一条 + 流式前几行 SSE）
#   clean   删除验收报告
#
# 上游默认本机 ollama（:11434，模型 qwen3:4b），需已在运行。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

GW_PORT=8000
UPSTREAM="http://127.0.0.1:11434"
MODEL="qwen3:4b"
REPORT="$HANDSON_ROOT/results/gateway_01_proxy_card.md"
export PYTHONPATH="$HANDSON_ROOT/gateway${PYTHONPATH:+:$PYTHONPATH}"

step() { echo; echo "=====> [$1] $2"; }

free_port() {
    # 残留旧网关占端口时，新服务绑定失败、请求全打到旧代码（engine 15 同款坑）
    local pids p cmd
    pids=$(lsof -tiTCP:"$GW_PORT" -sTCP:LISTEN 2>/dev/null || true)
    [ -z "$pids" ] && return 0
    for p in $pids; do
        cmd=$(ps -p "$p" -o command= 2>/dev/null || true)
        case "$cmd" in
            *minigw.proxy*)
                echo "       清理残留网关 pid=$p"
                kill "$p" 2>/dev/null || true ;;
            *) echo "端口 ${GW_PORT} 被其他程序占用（pid=${p}: ${cmd}），请手动处理" >&2; exit 1 ;;
        esac
    done
    sleep 1
}

ensure_upstream() {
    step "check" "上游 ollama 就绪检查"
    if ! curl -s -m 3 "$UPSTREAM/api/version" >/dev/null 2>&1; then
        echo "上游 ollama 未运行：先启动 ollama（菜单栏应用或 \`ollama serve\`）后重试" >&2
        exit 1
    fi
    # 不用 `ollama list | grep -q`：grep -q 匹配即退出，生产端收 SIGPIPE，
    # pipefail 会把整条管道判负（本机 grep 是 ugrep，必踩）——改用无管道的 ollama show
    if command -v ollama >/dev/null 2>&1 && ! ollama show "${MODEL}" >/dev/null 2>&1; then
        echo "ollama 缺少模型 ${MODEL}：执行 \`ollama pull ${MODEL}\` 后重试" >&2
        exit 1
    fi
    echo "       上游就绪：${UPSTREAM}（${MODEL}）"
}

warm_target() {
    # k6 计时前先让模型驻留显存（keepalive 默认 5 分钟，覆盖两次测量）
    curl -s -m 120 "$1/v1/chat/completions" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" >/dev/null
    echo "       预热完成：$1"
}

append_k6() {
    # 解析四份 K6SUM 摘要：串行对（VU=1）判附加延迟，并发对（VU=30）作吞吐背景
    local env_py report="$1"
    env_py=$(llm_python)
    "$env_py" - "$report" <<'PYEOF'
import re, sys, time

report = sys.argv[1]

def parse(path, name):
    txt = open(path).read()
    m = re.search(r"K6SUM p50_ms=([\d.]+) p90_ms=([\d.]+) reqs=(\d+) fail_rate=([\d.]+)", txt)
    if not m:
        sys.exit(f"k6 摘要解析失败（{name}）: {txt[-300:]}")
    return dict(p50=float(m.group(1)), p90=float(m.group(2)),
                n=int(m.group(3)), fail=float(m.group(4)))

ds = parse("/tmp/k6_direct_seq.txt", "direct-seq")
gs = parse("/tmp/k6_gw_seq.txt", "gateway-seq")
dp = parse("/tmp/k6_direct_par.txt", "direct-par")
gp = parse("/tmp/k6_gw_par.txt", "gateway-par")
delta = round(gs["p50"] - ds["p50"], 2)
# 串行口径无上游排队噪声，毫秒级开销可稳定分辨（并发口径 p50 被上游队列主导，
# 两次独立测量的差全是噪声，只作背景记录）
ok = abs(delta) < 30 and ds["fail"] == 0 and gs["fail"] == 0

def table(title, a, b):
    return (f"\n### {title}\n\n"
            "| 路径 | p50 (ms) | p90 (ms) | 请求数 | 失败率 |\n"
            "|:---|---:|---:|---:|---:|\n"
            f"| 直连上游 | {a['p50']} | {a['p90']} | {a['n']} | {a['fail']} |\n"
            f"| 经网关 | {b['p50']} | {b['p90']} | {b['n']} | {b['fail']} |\n")

with open(report, "a", encoding="utf-8") as f:
    f.write("\n## 验收 ④：网关附加延迟（k6，max_tokens=1 短请求）\n")
    f.write(table("串行口径（VU=1 × 200 请求）——附加延迟判定", ds, gs))
    f.write(f"| **附加延迟（p50 差）** | **{delta}** | | | |\n")
    f.write(f"\n- 判定（|Δ| < 30 ms 且两侧失败率 0）：{'✅ 达标' if ok else '❌ 未达标'}\n")
    f.write(table("并发口径（VU=30 × 100 请求）——吞吐背景（不判定）", dp, gp))
    f.write("\n- 口径说明：30 并发下 p50 由上游内部排队主导（两侧同担），两次独立测量的\n"
            "  差是运行间噪声；串行口径把排队噪声剥掉，才量得出毫秒级的转发开销。\n")
    f.write(f"- 记录时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
print(f"       附加延迟（串行 p50 差）= {delta} ms（{'达标' if ok else '未达标'}）")
PYEOF
}

do_apply() {
    ensure_upstream
    local env_py
    env_py=$(llm_python)
    free_port

    step "apply" "后台拉起 minigw（:${GW_PORT} → ${UPSTREAM}）"
    "$env_py" -m minigw.proxy --upstream "$UPSTREAM" --port "$GW_PORT" \
        > /tmp/minigw_01.log 2>&1 &
    gw_pid=$!
    trap 'kill "${gw_pid:-}" 2>/dev/null || true' EXIT

    step "apply" "等待 /health 就绪"
    # 用 curl -fsS 的退出码判断（200 才算 ok），不用 grep -q 管道（SIGPIPE 坑）
    for _ in $(seq 1 30); do
        curl -fsS -m 2 "http://127.0.0.1:$GW_PORT/health" >/dev/null 2>&1 && break
        sleep 1
    done
    curl -fsS -m 2 "http://127.0.0.1:$GW_PORT/health" >/dev/null || {
        echo "网关未就绪，日志："; tail -20 /tmp/minigw_01.log; exit 1; }

    step "apply" "验收 ①②③：透传 / 流式一致性 / Request-Id"
    "$env_py" proxy_skeleton_lab.py \
        --gateway "http://127.0.0.1:$GW_PORT" --upstream "$UPSTREAM" \
        --model "$MODEL" --out "$REPORT" | tail -14

    step "apply" "验收 ④：k6 附加延迟（串行判定 + 并发背景）"
    warm_target "$UPSTREAM"
    k6 run -e TARGET="$UPSTREAM" -e MODEL="$MODEL" -e VUS=1 -e ITERS=200 --quiet k6_overhead.js \
        > /tmp/k6_direct_seq.txt 2>&1
    k6 run -e TARGET="$UPSTREAM" -e MODEL="$MODEL" -e VUS=30 -e ITERS=100 --quiet k6_overhead.js \
        > /tmp/k6_direct_par.txt 2>&1
    warm_target "http://127.0.0.1:$GW_PORT"
    k6 run -e TARGET="http://127.0.0.1:$GW_PORT" -e MODEL="$MODEL" -e VUS=1 -e ITERS=200 --quiet k6_overhead.js \
        > /tmp/k6_gw_seq.txt 2>&1
    k6 run -e TARGET="http://127.0.0.1:$GW_PORT" -e MODEL="$MODEL" -e VUS=30 -e ITERS=100 --quiet k6_overhead.js \
        > /tmp/k6_gw_par.txt 2>&1
    append_k6 "$REPORT"

    step "apply" "网关退出（trap 兜底）"
    kill "$gw_pid" 2>/dev/null || true
    wait "$gw_pid" 2>/dev/null || true
    echo "验收报告: $REPORT"
}

do_observe() {
    ensure_upstream
    local env_py
    env_py=$(llm_python)
    free_port

    step "observe" "拉起网关（:${GW_PORT}）"
    "$env_py" -m minigw.proxy --upstream "$UPSTREAM" --port "$GW_PORT" \
        > /tmp/minigw_01.log 2>&1 &
    gw_pid=$!
    trap 'kill "${gw_pid:-}" 2>/dev/null || true' EXIT
    for _ in $(seq 1 30); do
        curl -fsS -m 2 "http://127.0.0.1:$GW_PORT/health" >/dev/null 2>&1 && break
        sleep 1
    done

    step "observe" "冒烟：非流式一条（思考模型：正文可能为空，空则打印思考节选）"
    curl -s -m 300 "http://127.0.0.1:$GW_PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"你好，一句话自我介绍\"}],\"max_tokens\":400}" \
        | "$env_py" -c "
import json, sys
m = json.load(sys.stdin)['choices'][0]['message']
ans = m.get('content') or ''
if ans.strip():
    print('回答:', ans[:100])
else:
    print('（正文为空，思考节选）:', (m.get('reasoning') or '')[:60], '……')
"

    step "observe" "冒烟：流式 SSE 前 10 行（看到 data: {...} 一条条推就是流）"
    curl -sN -m 30 "http://127.0.0.1:$GW_PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"$MODEL\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"数到三\"}],\"max_tokens\":24}" \
        2>/dev/null | head -10 || true

    step "observe" "网关结构化日志（末 6 行：每请求一行 JSON，含 ttft_ms/total_ms）"
    tail -6 /tmp/minigw_01.log || true

    kill "$gw_pid" 2>/dev/null || true
    wait "$gw_pid" 2>/dev/null || true
}

do_clean() {
    step "clean" "删除验收报告"
    rm -f "$REPORT"
    echo "已删除 $(basename "$REPORT")；minigw/{proxy,sse}.py 是网关模块，不删"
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

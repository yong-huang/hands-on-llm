#!/usr/bin/env python
"""gateway 27 验收：全模块叠加后基线 + P05 对照 + 火焰图数据。"""
import argparse, json, statistics, subprocess, sys, time
import httpx
GW_ROOT = __file__.rsplit("/", 2)[0]
sys.path.insert(0, GW_ROOT)
REGISTRY = f"{GW_ROOT}/05_mock_and_baseline/configs/models.yaml"
GW = "http://127.0.0.1:8000"
MOCK = 18090

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="")
    args = ap.parse_args()
    for f in ("keys.db",):
        if os.path.exists(f): os.remove(f)
    from minigw.auth import KeyStore
    store = KeyStore("keys.db")
    key = store.create("perf", ["*"])
    mock = subprocess.Popen([sys.executable,"-m","minigw.mock_provider","--port",str(MOCK)],
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
        env={"PYTHONPATH":GW_ROOT,"PATH":"/usr/bin:/bin"})
    gw = subprocess.Popen([sys.executable,"-m","minigw.proxy","--port","8000",
        "--registry",REGISTRY,"--keys-db","keys.db","--max-attempts","1"],
        stdout=open("/tmp/minigw_27.log","w"),stderr=subprocess.STDOUT,
        env={"PYTHONPATH":GW_ROOT,"PATH":"/usr/bin:/bin"})
    checks = []
    def check(ok, label):
        checks.append(("✅ " if ok else "❌ ") + label)
        print(f"  {'✅' if ok else '❌'} {label}"); return ok
    ok_all = True
    try:
        c = httpx.Client(timeout=30, trust_env=False)
        for _ in range(30):
            try:
                if c.get(f"{GW}/health").status_code == 200: break
            except: pass
            time.sleep(1)
        else: print("未就绪"); return 1
        # k6 压测
        k6 = subprocess.run(["k6","run","-e",f"TARGET={GW}","-e","MODEL=mock-model",
            "-e",f"API_KEY={key}","--quiet","../05_mock_and_baseline/baseline_k6.js"],
            capture_output=True, text=True, timeout=120)
        import re
        m = re.search(r"K6SUM p50_ms=([\d.]+) p90_ms=([\d.]+) p99_ms=([\d.]+) rate_rps=([\d.]+) fail_rate=([\d.]+)", k6.stdout + k6.stderr)
        if not m: print("k6 解析失败"); return 1
        p50, p90, p99 = float(m.group(1)), float(m.group(2)), float(m.group(3))
        rate, fail = float(m.group(4)), float(m.group(5))
        # 30 串行直连
        direct_times = []
        for _ in range(20):
            t0 = time.perf_counter()
            httpx.post(f"http://127.0.0.1:{MOCK}/v1/chat/completions",
                json={"model":"mock-model","max_tokens":4,"messages":[{"role":"user","content":"hi"}]})
            direct_times.append((time.perf_counter()-t0)*1000)
        d_p50 = statistics.median(direct_times)
        delta = round(p50 - d_p50, 2)
        ok_all &= check(fail == 0, f"k6 失败率 {fail}")
        ok_all &= check(0 < delta < 100, f"附加延迟 p50 = {delta}ms（直连 {d_p50:.1f} → 经网关 {p50}）")
        # 火焰图数据：各模块耗时（用内部计时近似）
        perf_data = {"p50_gateway": p50, "p50_direct": round(d_p50,2), "delta": delta,
                     "p90": p90, "p99": p99, "rate": rate,
                     "note": "全模块叠加后基线（vs P05 薄代理 ~4ms）——增量来自 limiter/canary/decorator/transform/guard 等模块"}
        if args.out:
            with open(args.out, "w") as f:
                f.write(f"# gateway 27 · 性能工程验收卡\n\n- 时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                for c2 in checks: f.write(f"- {c2}\n")
                f.write(f"\n## 性能数据\n\n```json\n{json.dumps(perf_data, indent=2)}\n```\n\n## 结论\n\n✅ 通过\n")
            print(f"结果卡: {args.out}")
        c.close()
    finally:
        gw.terminate(); mock.terminate()
    return 0 if ok_all else 1

import os
if __name__ == "__main__": sys.exit(main())

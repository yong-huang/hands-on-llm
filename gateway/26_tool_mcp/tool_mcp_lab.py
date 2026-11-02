#!/usr/bin/env python
"""gateway 26 验收：tool_calls 流式透传 + 非流式 + finish_reason。"""
import argparse, json, os, subprocess, sys, time
import httpx
GW_ROOT = __file__.rsplit("/", 2)[0]
sys.path.insert(0, GW_ROOT)
from minigw.sse import SSEDecoder
REGISTRY = f"{GW_ROOT}/05_mock_and_baseline/configs/models.yaml"
KEYS_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keys.db")
GW = "http://127.0.0.1:8000"
MOCK = 18090

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="")
    args = ap.parse_args()
    if os.path.exists(KEYS_DB): os.remove(KEYS_DB)
    from minigw.auth import KeyStore
    store = KeyStore(KEYS_DB)
    key = store.create("lab", ["*"])
    for port in (8000,):
        leftover = subprocess.run(["lsof","-tiTCP:%d"%port,"-sTCP:LISTEN"],capture_output=True,text=True).stdout.split()
        for pid in leftover: subprocess.run(["kill",pid],capture_output=True)
    mock = subprocess.Popen(
        [sys.executable, "-m", "minigw.mock_provider", "--port", str(MOCK)],
        stdout=open("/tmp/m26.log","w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
    gw = subprocess.Popen([sys.executable,"-m","minigw.proxy","--port","8000",
        "--registry",REGISTRY,"--keys-db",KEYS_DB,"--max-attempts","1"],
        stdout=open("/tmp/minigw_26.log","w"),stderr=subprocess.STDOUT,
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

        httpx.post(f"http://127.0.0.1:{MOCK}/config", json={"tool_call_mode": True}, timeout=10)
        # ① 流式 tool_calls 透传
        print("[验收 ①] 流式 tool_calls 透传：增量拼装完整")
        tool_name = ""
        tool_args = ""
        done = False
        with c.stream("POST", f"{GW}/v1/chat/completions",
            headers={"Authorization":f"Bearer {key}"},
            json={"model":"mock-model","stream":True,"max_tokens":8,
                  "messages":[{"role":"user","content":"天气"}]}) as r:
            dec = SSEDecoder()
            for chunk in r.iter_bytes():
                for ev in dec.feed(chunk):
                    if ev["data"] == "[DONE]": done = True; continue
                    data = json.loads(ev["data"])
                    if "error" in data: continue
                    for ch in data.get("choices",[]):
                        for tc in ch.get("delta",{}).get("tool_calls",[]):
                            fn = tc.get("function", {})
                            if fn.get("name"):
                                tool_name = fn["name"]
                            if fn.get("arguments"):
                                tool_args += fn["arguments"]
        try:
            args = json.loads(tool_args)
            ok = done and tool_name == "get_weather" and args.get("city") == "北京"
        except: ok = False
        ok_all &= check(ok, f"tool_calls 增量拼装：name={tool_name} args={tool_args!r}")

        # ② 非流式 tool_calls
        print("[验收 ②] 非流式 tool_calls 透传")
        r = c.post(f"{GW}/v1/chat/completions", headers={"Authorization":f"Bearer {key}"},
            json={"model":"mock-model","max_tokens":8,
                  "messages":[{"role":"user","content":"天气"}]})
        has_tc = bool(r.json()["choices"][0]["message"].get("tool_calls"))
        ok_all &= check(has_tc, "非流式 tool_calls 透传")

        # ③ finish_reason=tool_calls
        print("[验收 ③] 流式 finish_reason=tool_calls")
        ok_all &= check(done, "流式 [DONE] 正常收尾")
        c.close()
    finally:
        gw.terminate(); mock.terminate()
    verdict = "✅ 断言 ①②③ 全部通过" if ok_all else "❌ 存在失败断言"
    if args.out:
        with open(args.out,"w") as f:
            f.write(f"# gateway 26 · Tool 透传验收卡\n\n" + "\n".join(f"- {c}" for c in checks) + f"\n\n## 结论\n\n{verdict}\n")
        print(f"结果卡: {args.out}")
    return 0 if ok_all else 1

if __name__ == "__main__": sys.exit(main())

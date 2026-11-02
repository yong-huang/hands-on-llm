#!/usr/bin/env python
"""gateway 31 (capstone): soak test + experiment archive."""
import argparse, json, os, subprocess, sys, time
import httpx
GW_ROOT = __file__.rsplit("/", 2)[0]
sys.path.insert(0, GW_ROOT)

REGISTRY = os.path.join(GW_ROOT, "05_mock_and_baseline", "configs", "models.yaml")
GW = "http://127.0.0.1:8000"
MOCK = 18090

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    for f in ("keys.db", "ledger.db"):
        if os.path.exists(f): os.remove(f)
    from minigw.auth import KeyStore
    store = KeyStore("keys.db")
    key = store.create("soak", ["*"])
    mock = subprocess.Popen(
        [sys.executable, "-m", "minigw.mock_provider", "--port", str(MOCK)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
    gw = subprocess.Popen(
        [sys.executable, "-m", "minigw.proxy", "--port", "8000",
         "--registry", REGISTRY, "--keys-db", "keys.db",
         "--ledger-db", "ledger.db",
         "--tokenizer-dir", os.path.expanduser(
             "~/models/mlx/Qwen3-4B-Instruct-2507-4bit"),
         "--max-attempts", "2"],
        stdout=open("/tmp/minigw_31.log", "w"), stderr=subprocess.STDOUT,
        env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
    checks = []
    def check(ok, label):
        marks = "PASS" if ok else "FAIL"
        checks.append(marks + " " + label)
        print("  " + marks + " " + label)
        return ok
    ok_all = True
    try:
        c = httpx.Client(timeout=30, trust_env=False)
        for _ in range(30):
            try:
                if c.get(GW + "/health").status_code == 200: break
            except httpx.HTTPError: pass
            time.sleep(1)
        else:
            print("gateway not ready"); return 1
        # k6 soak
        k6 = subprocess.run(
            ["k6", "run", "-e", "TARGET=" + GW, "-e", "MODEL=mock-model",
             "-e", "API_KEY=" + key, "--quiet",
             "../05_mock_and_baseline/baseline_k6.js"],
            capture_output=True, text=True, timeout=120)
        import re
        m = re.search(
            r"K6SUM p50_ms=([\d.]+) p90_ms=([\d.]+) p99_ms=([\d.]+) "
            r"rate_rps=([\d.]+) fail_rate=([\d.]+)",
            k6.stdout + k6.stderr)
        if not m:
            print("k6 parse failed"); return 1
        p50 = float(m.group(1))
        p90 = float(m.group(2))
        p99 = float(m.group(3))
        rate = float(m.group(4))
        fail = float(m.group(5))
        ok_all = check(fail <= 0.01,
            "soak p50={} p90={} p99={} fail={:.1%}".format(p50, p90, p99, fail))
        stats = c.get(GW + "/internal/ledger").json()
        ok_all = check(stats["rows"] > 0,
            "ledger rows={}".format(stats["rows"]))
        mock.terminate(); mock.wait()
        mock = subprocess.Popen(
            [sys.executable, "-m", "minigw.mock_provider", "--port", str(MOCK)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env={"PYTHONPATH": GW_ROOT, "PATH": "/usr/bin:/bin"})
        time.sleep(2)
        r = c.post(GW + "/v1/chat/completions",
            headers={"Authorization": "Bearer " + key},
            json={"model": "mock-model", "max_tokens": 4,
                  "messages": [{"role": "user", "content": "recovery"}]})
        ok_all = check(r.status_code == 200,
            "upstream restart recovery -> {}".format(r.status_code))
        c.close()
    finally:
        gw.terminate(); mock.terminate()
    verdict = "ALL PASS" if ok_all else "HAS FAILURES"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("# gateway 31 capstone\n\n")
            for c2 in checks: f.write("- " + c2 + "\n")
            f.write("\n## verdict\n\n" + verdict + "\n")
        print("card:", args.out)
    return 0 if ok_all else 1

if __name__ == "__main__":
    sys.exit(main())

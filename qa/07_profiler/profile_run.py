"""profile_run.py — 实验 07 驱动：植入 4 个性能缺陷 → trace 证据 → 修复前后提速 → 与 Perfetto trace_processor 交叉验证。

被测对象是 framework/perf_defects.py 的小型解码循环（8 层 Transformer block + KV cache，torch MPS）。
每个缺陷跑三遍计时（取每步毫秒的中位数），再用 torch.profiler 采一份 Chrome Trace：
  自写分析器（framework/trace_tools.py）给出热点表、空闲间隙、同步 / 搬运次数——这是定位证据；
  Perfetto 的 trace_processor_shell 对同一份 trace 跑 SQL——与自写分析器交叉验证。
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from framework import perf_defects                                              # noqa: E402
from framework.trace_tools import analyze, load_events                          # noqa: E402

DEFECTS: list[str | None] = [None, *perf_defects.DEFECTS]
NAME = {None: "baseline"}


def label(d: str | None) -> str:
    return NAME.get(d, d)


def measure(defect: str | None, repeats: int, **kw) -> float:
    return statistics.median(perf_defects.run(defect, **kw)["step_ms"] for _ in range(repeats))


def evidence(defect: str, rep: dict, base: dict) -> str:
    """从分析器输出里挑出能定位该缺陷的证据（数字都来自 trace）。"""
    ops, bops = rep["sync_ops"], base["sync_ops"]
    if defect == "extra_sync":
        return (f"空闲间隙 {base['idle']['count']} → {rep['idle']['count']} 次，总时长 {base['idle']['total_us'] / 1e3:.1f} → "
                f"{rep['idle']['total_us'] / 1e3:.1f}ms：CPU 频繁停下等 GPU")
    if defect == "rebuild_graph":
        copies = sum(v for k, v in ops.items() if "copy" in k.lower() or k == "aten::to")
        bcopies = sum(v for k, v in bops.items() if "copy" in k.lower() or k == "aten::to")
        top = rep["hotspots_nested"][0]
        return f"搬运类算子 {bcopies} → {copies} 次；最热算子变成 {top['name']}（{top['count']} 次，{top['total_us'] / 1e3:.1f}ms）"
    if defect == "cpu_roundtrip":
        return (f"aten::item {bops.get('aten::item', 0)} → {ops.get('aten::item', 0)} 次、aten::_to_copy "
                f"{bops.get('aten::_to_copy', 0)} → {ops.get('aten::_to_copy', 0)} 次：每层一次 GPU→CPU 往返")
    if defect == "slow_attention":
        cnt = lambda r: sum(h["count"] for h in r["hotspots_nested"] if h["name"] in ("aten::matmul", "aten::softmax"))   # noqa: E731
        return f"aten::matmul + aten::softmax 调用 {cnt(base)} → {cnt(rep)} 次（按头循环，16 个小 kernel 代替批量计算）"
    return "基线"


def perfetto_top3(trace: Path, shell: Path) -> list[tuple[str, float, int]]:
    """用 Perfetto trace_processor 对同一份 trace 跑 SQL：按名字汇总耗时取前三。

    口径限定 cat='cpu_op'：trace 里还有一条 'Trace' 类目的「PyTorch Profiler (0)」包装事件
    （覆盖整个会话，不在算子线程上），不排除会稳居第一，与自写分析器的口径就不可比了。
    """
    sql = ("select name, count(*) as n, sum(dur) / 1000.0 as total_us from slice "
           "where dur > 0 and cat = 'cpu_op' group by name order by total_us desc limit 3")
    out = subprocess.run([str(shell), str(trace), "-Q", sql], capture_output=True, text=True, timeout=120).stdout
    rows = [r for r in csv.reader(io.StringIO(out)) if len(r) == 3 and r[0] != "name"]
    return [(r[0], float(r[2]), int(r[1])) for r in rows]


def breakdown(steps: int, trace_path: Path, **kw) -> dict:
    """请求耗时拆解：prefill、decode 每步、采样、框架开销（空闲间隙 / 步数）。"""
    base = perf_defects.run(None, steps=steps, **kw)
    rep = analyze(trace_path)
    d = kw.get("d", 1024)
    logits = torch.randn(1, d, device="mps")
    head = torch.randn(d, 32000, device="mps")
    for _ in range(3):
        (logits @ head).argmax(-1)
    torch.mps.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        (logits @ head).argmax(-1)
    torch.mps.synchronize()
    sampling_ms = (time.perf_counter() - t) / 20 * 1e3
    return {"prefill_ms": base["prefill_ms"], "decode_step_ms": base["step_ms"], "sampling_ms": sampling_ms,
            "framework_ms_per_step": rep["idle"]["total_us"] / 1e3 / steps, "steps": steps}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--tmp", default="tmp")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    shell = Path(cfg["perfetto"]["trace_processor_shell"]).expanduser()
    kw = {k: cfg["workload"][k] for k in ("steps", "layers", "d", "heads", "prompt")}
    reps, t0 = {}, time.perf_counter()
    print("=====> [measure] 每个缺陷计时 3 遍（每步毫秒取中位数）")
    for d in DEFECTS:
        perf_defects.run(d, steps=4)                                   # 预热：首次运行含 kernel 编译
        ms = measure(d, cfg["repeats"], **kw)
        trace = tmp / f"trace_{label(d)}.json"
        perf_defects.profile(d, str(trace), steps=cfg["profile_steps"], **{k: v for k, v in kw.items() if k != "steps"})
        reps[d] = {"step_ms": ms, "trace": analyze(trace), "trace_path": str(trace)}
        print(f"  {label(d):15s} {ms:7.2f} ms/步  空闲间隙 {reps[d]['trace']['idle']['count']} 次 / {reps[d]['trace']['idle']['total_us'] / 1e3:.1f}ms")
    base_ms = reps[None]["step_ms"]
    print("=====> [cross-check] 与 Perfetto trace_processor 交叉验证（Top3 算子及耗时）")
    for d in DEFECTS:
        mine = perfetto_top3(Path(reps[d]["trace_path"]), shell)
        own = [(h["name"], h["total_us"], h["count"]) for h in reps[d]["trace"]["hotspots_nested"][:3]]
        err = max(abs(a[1] - b[1]) / b[1] for a, b in zip(mine, own)) if mine and all(a[0] == b[0] for a, b in zip(mine, own)) else float("inf")
        reps[d]["cross"] = {"perfetto": mine, "own": own, "max_rel_err": err}
        print(f"  {label(d):15s} Top3 {'一致' if err < 0.01 else '不一致'}，最大相对误差 {err:.2%}")
    print("=====> [breakdown] 请求耗时拆解")
    bd = breakdown(cfg["profile_steps"], Path(reps[None]["trace_path"]), **{k: v for k, v in kw.items() if k != "steps"})
    print(f"  prefill {bd['prefill_ms']:.1f}ms | decode {bd['decode_step_ms']:.2f}ms/步 | 采样 {bd['sampling_ms']:.3f}ms | 框架开销 {bd['framework_ms_per_step']:.3f}ms/步")
    secs = time.perf_counter() - t0
    ok_cross = all(r["cross"]["max_rel_err"] < 0.01 for r in reps.values())
    ok_speed = sum(reps[d]["step_ms"] / base_ms >= 1.5 for d in DEFECTS[1:]) >= 3
    card = (Path(args.config).resolve().parent.parent / cfg["outputs"]["card"]).resolve()
    write_card(card, cfg, reps, bd, secs)
    (tmp / "profile.json").write_text(json.dumps({label(d): {k: v for k, v in r.items() if k != "trace_path"} for d, r in reps.items()},
                                                 ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\n交叉验证 {'通过' if ok_cross else '未通过'}，提速 ≥ 1.5× 的缺陷 {sum(r['step_ms'] / base_ms >= 1.5 for d, r in reps.items() if d)} / 4，耗时 {secs / 60:.1f} 分钟 → {card}")
    return 0 if ok_cross and ok_speed else 1


def write_card(path: Path, cfg: dict, reps: dict, bd: dict, secs: float) -> None:
    L = [f"# stackqa 07 · 性能剖析（4 个植入缺陷的定位证据）\n",
         f"- 机器：{platform.machine()}，macOS {platform.mac_ver()[0]}；torch {torch.__version__}（MPS）；"
         f"负载：{cfg['workload']['layers']} 层 Transformer block，d = {cfg['workload']['d']}，{cfg['workload']['heads']} 头，prefill {cfg['workload']['prompt']} token 后解码；"
         f"耗时 {secs / 60:.1f} 分钟；生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}",
         "- 工具：torch.profiler（MPS 下只有 CPU 侧算子事件，没有 GPU kernel 时间）→ Chrome Trace → 自写分析器 + Perfetto trace_processor 交叉验证\n",
         "## 一、四个缺陷的证据与修复收益\n",
         "| 缺陷 | 每步耗时 (ms) | 相对基线 | 定位证据（来自 trace） |", "|:---|---:|---:|:---|"]
    for d in DEFECTS:
        r = reps[d]
        L.append(f"| {label(d)}{'：' + perf_defects.DESC[d] if d else '（修复后的状态）'} | {r['step_ms']:.2f} | {r['step_ms'] / reps[None]['step_ms']:.2f}× | {evidence(d, r['trace'], reps[None]['trace'])} |")
    L += ["\n## 二、与 Perfetto trace_processor 交叉验证（同口径：所有事件按名字汇总）\n",
          "| trace | Top3 算子（Perfetto SQL） | 最大相对误差 | 结论 |", "|:---|:---|---:|:---:|"]
    for d in DEFECTS:
        c = reps[d]["cross"]
        L.append(f"| {label(d)} | {'；'.join(f'{n} {us / 1e3:.1f}ms' for n, us, _ in c['perfetto'])} | {c['max_rel_err']:.3%} | {'✅' if c['max_rel_err'] < 0.01 else '❌'} |")
    L += ["", "## 三、基线的热点与空闲\n",
          "| 算子（最外层） | 次数 | 总耗时 (ms) | 占比 |", "|:---|---:|---:|---:|"]
    for h in reps[None]["trace"]["hotspots"][:6]:
        L.append(f"| {h['name']} | {h['count']} | {h['total_us'] / 1e3:.2f} | {h['pct']:.1%} |")
    idle = reps[None]["trace"]["idle"]
    L += ["", f"主线程空闲间隙：{idle['count']} 次，共 {idle['total_us'] / 1e3:.1f}ms（算子忙 {idle['busy_us'] / 1e3:.1f}ms）", "",
          "## 四、请求耗时拆解（基线）\n",
          "| 阶段 | 耗时 | 口径 |", "|:---|---:|:---|",
          f"| prefill | {bd['prefill_ms']:.1f} ms | {cfg['workload']['prompt']} 个 token 一次前向 |",
          f"| decode | {bd['decode_step_ms']:.2f} ms / 步 | 一个 token 走完全部层 |",
          f"| 采样 | {bd['sampling_ms']:.3f} ms | lm_head（d → 32000）+ argmax |",
          f"| 框架开销 | {bd['framework_ms_per_step']:.3f} ms / 步 | 算子之间的空闲间隙（Python 循环、profiler 自身） |"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

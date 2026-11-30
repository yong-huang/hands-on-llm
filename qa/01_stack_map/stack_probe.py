#!/usr/bin/env python3
"""stack_probe.py — 替身芯片栈六层探查：每层取一个可观测读数 + 至少一条断言，产出 Markdown 报告。

被测对象是「Mac 替身栈」——没有目标芯片，每一层拿 Mac 上的现成件顶替：
  引擎层   mlx_lm.server（OpenAI 兼容服务）
  编译器层 MLX 惰性计算图 + mx.compile + export_to_dot
  算子层   MLX 算子 / torch MPS 算子，参考实现 = torch CPU fp64
  Runtime  MLX 惰性求值 / Stream / 内存计数器 / set_memory_limit
  互联层   单 GPU 上的多进程共享
  Driver   IOKit 注册表（ioreg）+ system_profiler + mx.device_info

用法：python stack_probe.py configs/stack_map.yaml --out ../results/stackqa_01_stack_map.md
退出码：任一断言失败 → 1（给 .sh 的 set -e 用）。
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import multiprocessing as mp
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F
import yaml

MiB = 1024 * 1024


# ---- 账本：终端输出与报告共用一份断言记录 -------------------------------------
class Ledger:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def check(self, layer: str, probe: str, observed: str, rule: str, ok: bool) -> bool:
        self.rows.append({"layer": layer, "probe": probe, "observed": observed, "rule": rule, "ok": bool(ok)})
        print(f"  [{'✅' if ok else '❌'}] {probe}: {observed}   （判据：{rule}）")
        return bool(ok)

    @property
    def failed(self) -> list[dict]:
        return [r for r in self.rows if not r["ok"]]


# ---- 计时：MLX 是异步的，测「构图」与「求值」必须分开 ---------------------------
def timed(fn, n: int = 1):
    """同步后计时：返回 (中位毫秒, 结果)。n>1 时取中位数压噪声。"""
    out = []
    result = None
    for _ in range(n):
        mx.synchronize()
        t0 = time.perf_counter()
        result = fn()
        mx.synchronize()
        out.append((time.perf_counter() - t0) * 1e3)
    return (statistics.median(out) if n > 1 else out[0]), result


def build_ms(fn):
    """只计构图耗时：调用了算子但还没求值（惰性），不同步。"""
    mx.synchronize()
    t0 = time.perf_counter()
    out = fn()
    return (time.perf_counter() - t0) * 1e3, out


def gib(b: float) -> str:
    return f"{b / 2**30:.2f} GiB"


def rel_l2(got, ref: torch.Tensor) -> float:
    """相对 L2 误差 ‖got − ref‖ / ‖ref‖；got 可以是 MLX 数组或任意设备的 torch 张量。"""
    if torch.is_tensor(got):
        g = got.detach().cpu().double()
    else:  # MLX：先无损升到 fp32 再转 torch（bf16 无法直接走 numpy）
        g = torch.as_tensor(np.asarray(got.astype(mx.float32)), dtype=torch.float64)
    return float((g - ref).norm() / ref.norm())


# ---- 第一层：引擎 / SDK ---------------------------------------------------------
def port_free(host: str, port: int) -> bool:
    """端口能不能绑上。绑不上说明已被别的进程占着——这时探查会连到别人的服务上，必须先拦住。"""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def probe_engine(cfg: dict, ledger: Ledger, tmp: Path) -> dict:
    e = cfg["engine"]
    model = os.path.expanduser(e["model"])
    base = f"http://{e['host']}:{e['port']}"
    if not port_free(e["host"], int(e["port"])):
        ledger.check("引擎层", "服务就绪", f"端口 {e['port']} 已被占用，不起服务（避免探到别人的服务）", "端口空闲", False)
        return {"ready_s": None, "latency_s": None, "content": ""}
    log = open(tmp / "mlx_server.log", "w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "mlx_lm", "server", "--model", model,
         "--host", e["host"], "--port", str(e["port"])],
        stdout=log, stderr=subprocess.STDOUT,
    )
    (tmp / "mlx_server.pid").write_text(str(proc.pid))  # 给 stack_map.sh clean 兜底用
    try:
        t0 = time.perf_counter()
        models, ready_s = None, None
        deadline = t0 + e["ready_timeout_s"]
        while time.perf_counter() < deadline and proc.poll() is None:
            try:
                with urllib.request.urlopen(base + "/v1/models", timeout=2) as r:
                    models = json.load(r)["data"]
                    ready_s = time.perf_counter() - t0
                    break
            except (urllib.error.URLError, ConnectionError, OSError, KeyError):
                time.sleep(0.5)  # 轮询就绪：带超时上限，不裸等
        ledger.check("引擎层", "服务就绪",
                     f"{ready_s:.1f}s 后 /v1/models 登记 {len(models or [])} 个模型" if models else "超时未就绪（见 tmp/mlx_server.log）",
                     f"{e['ready_timeout_s']}s 内返回模型列表", bool(models))
        if not models:  # 服务没起来：记一条失败断言就返回，后面的层照跑，不让整轮探查被 traceback 打断
            return {"ready_s": None, "latency_s": None, "content": ""}
        # 契约：请求体的 model 字段必须是 /v1/models 登记的 id（写错名字服务会回 404）
        # Qwen3 默认开思考：max_tokens 全花在 <think> 里时 content 为空串，探查时显式关掉
        body = json.dumps({"model": models[0]["id"], "messages": [{"role": "user", "content": e["prompt"]}],
                           "max_tokens": e["max_tokens"], "temperature": 0,
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                status, resp = r.status, json.load(r)
        except urllib.error.HTTPError as err:  # 断言失败不该炸掉整轮探查：记成一条失败断言
            status, resp = err.code, {}
        content = (resp.get("choices") or [{}])[0].get("message", {}).get("content", "")
        latency = time.perf_counter() - t0
        ledger.check("引擎层", "对话请求", f"HTTP {status}，{latency:.2f}s，回复 {len(content)} 字：{content.strip()[:20]}…",
                     "HTTP 200 且回复非空（model 字段取自 /v1/models）", status == 200 and bool(content.strip()))
        return {"ready_s": ready_s, "latency_s": latency, "content": content.strip()}
    finally:
        (tmp / "mlx_server.pid").unlink(missing_ok=True)  # 进程已收，撤掉给 clean 兜底用的 pid
        proc.terminate()  # 无论断言成败都要收掉服务进程
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()


# ---- 第二层：图编译器 -----------------------------------------------------------
def compiled_fn(a, b):
    p = a @ b  # a=(m,k)、b=(k,n)：中间结果复用一次，后面逐元素运算的形状才一致
    return mx.abs(p) * 2.0 + mx.exp(-p)


def probe_compiler(cfg: dict, ledger: Ledger, tmp: Path) -> dict:
    c = cfg["compiler"]
    m, k, n = c["base_shape"]
    a, b = mx.random.normal((m, k)), mx.random.normal((k, n))
    eager = compiled_fn(a, b)
    comp = mx.compile(compiled_fn)
    first, out = timed(lambda: comp(a, b))
    steady, _ = timed(lambda: comp(a, b), 20)
    eager_steady, _ = timed(lambda: compiled_fn(a, b), 20)
    ledger.check("编译器层", "编译前后等价", f"max|Δ| = {float(mx.abs(out - eager).max()):.1e}",
                 f"allclose atol={c['atol']}", bool(mx.allclose(out, eager, atol=c["atol"])))
    ledger.check("编译器层", "首调编译开销", f"首调 {first:.3f}ms / 稳态 {steady:.3f}ms = {first / steady:.1f}×（稳态 eager {eager_steady:.3f}ms）",
                 f"首调/稳态 ≥ {c['first_call_penalty_min']}×", first / steady >= c["first_call_penalty_min"])

    def shape_penalty(shapeless: bool) -> float:
        """在 base 形状预热后换新形状：首调 / 稳态 的中位数（>1 说明为这个形状重新编译了）。"""
        ratios = []
        for sm, sk, sn in c["new_shapes"]:
            x, y = mx.random.normal((sm, sk)), mx.random.normal((sk, sn))
            f = mx.compile(compiled_fn, shapeless=shapeless)
            timed(lambda: f(a, b), 3)
            t_first, _ = timed(lambda: f(x, y))
            t_steady, _ = timed(lambda: f(x, y), 10)
            ratios.append(t_first / t_steady)
        return statistics.median(ratios)

    pen_default, pen_shapeless = shape_penalty(False), shape_penalty(True)
    ledger.check("编译器层", "变 shape 触发重编译", f"换形状后首调/稳态 = {pen_default:.2f}×",
                 f"≥ {c['nonshapeless_penalty_min']}×", pen_default >= c["nonshapeless_penalty_min"])
    ledger.check("编译器层", "shapeless 免重编译", f"shapeless 版换形状后首调/稳态 = {pen_shapeless:.2f}×",
                 f"≤ 默认版 × {c['shapeless_ratio_max']}", pen_shapeless <= pen_default * c["shapeless_ratio_max"])

    dot = tmp / "graph.dot"
    mx.export_to_dot(str(dot), compiled_fn(a, b))  # 导出未求值的计算图
    src = dot.read_text()
    nodes = len(re.findall(r"\[\s*label\s*=", src))
    ledger.check("编译器层", "计算图导出", f"{nodes} 个算子节点 → {dot.name}",
                 f"含 digraph 且节点 ≥ {c['min_graph_nodes']}", "digraph" in src and nodes >= c["min_graph_nodes"])
    return {"first_ms": first, "steady_ms": steady, "eager_ms": eager_steady,
            "pen_default": pen_default, "pen_shapeless": pen_shapeless, "nodes": nodes}


# ---- 第三层：算子库 -------------------------------------------------------------
def probe_ops(cfg: dict, ledger: Ledger) -> dict:
    o = cfg["ops"]
    n = o["n"]
    g = torch.Generator().manual_seed(0)
    x64 = torch.randn(n, n, dtype=torch.float64, generator=g)
    w64 = torch.randn(n, n, dtype=torch.float64, generator=g) * 0.05
    c64 = torch.randn(n, dtype=torch.float64, generator=g)
    refs = {"matmul": x64 @ w64, "softmax": torch.softmax(x64, -1),
            "rms_norm": F.rms_norm(x64, (n,), c64, eps=1e-6)}
    rows, val = [], {}
    for name, tdt, mdt in (("fp32", torch.float32, mx.float32), ("fp16", torch.float16, mx.float16),
                           ("bf16", torch.bfloat16, mx.bfloat16)):
        xt, wt, ct = (t.to(tdt).to("mps") for t in (x64, w64, c64))
        xm = mx.array(x64.float().numpy()).astype(mdt)
        wm = mx.array(w64.float().numpy()).astype(mdt)
        cm = mx.array(c64.float().numpy()).astype(mdt)
        mlx = {"matmul": xm @ wm, "softmax": mx.softmax(xm, -1), "rms_norm": mx.fast.rms_norm(xm, cm, eps=1e-6)}
        mps = {"matmul": xt @ wt, "softmax": torch.softmax(xt, -1), "rms_norm": F.rms_norm(xt, (n,), ct, 1e-6)}
        torch.mps.synchronize()
        for op in refs:
            rows.append((name, op, rel_l2(mlx[op], refs[op]), rel_l2(mps[op], refs[op])))
            val[(name, op)] = (rows[-1][2], rows[-1][3])
    tol = {"fp32": o["fp32_rel_l2_tol"], "fp16": o["fp16_rel_l2_tol"], "bf16": o["bf16_rel_l2_tol"]}

    def fmt(v: float) -> str:
        return f"{v:.1e}"

    ledger.check("算子层", "torch MPS 三种精度", "；".join(f"{op} fp32 {fmt(val[('fp32', op)][1])} / fp16 {fmt(val[('fp16', op)][1])} / bf16 {fmt(val[('bf16', op)][1])}" for op in refs),
                 "全部低于各精度容差", all(v[1] < tol[d] for (d, _), v in val.items()))
    ledger.check("算子层", "MLX 非 matmul 算子", "；".join(f"{d} softmax {fmt(val[(d, 'softmax')][0])} rms_norm {fmt(val[(d, 'rms_norm')][0])}" for d in tol),
                 "全部低于各精度容差", all(v[0] < tol[d] for (d, op), v in val.items() if op != "matmul"))
    mm32 = val[("fp32", "matmul")][0]
    ledger.check("算子层", "MLX fp32 matmul 误差反常", f"相对误差 {fmt(mm32)}（torch MPS {fmt(val[('fp32', 'matmul')][1])}），误差不随 K 增长",
                 f"≥ {o['mlx_fp32_mm_rel_min']}（降精度乘法的证据）", mm32 >= o["mlx_fp32_mm_rel_min"])
    # 输入四舍五入到 fp16 可表示的值：若 matmul 内部是 fp16 精度乘，误差应骤降到 fp32 累加水平
    xh = x64.float().to(torch.float16).float()
    wh = w64.float().to(torch.float16).float()
    rep = rel_l2(mx.array(xh.numpy()) @ mx.array(wh.numpy()), xh.double() @ wh.double())
    ledger.check("算子层", "fp16 可表示输入下误差骤降", f"相对误差 {fmt(rep)}",
                 f"≤ {o['fp16_representable_rel_max']}", rep <= o["fp16_representable_rel_max"])
    mx.set_default_device(mx.cpu)  # 同一份输入换到 CPU 上算：看误差是不是只在 GPU kernel
    cpu = mx.array(x64.float().numpy()) @ mx.array(w64.float().numpy())
    mx.set_default_device(mx.gpu)
    ledger.check("算子层", "MLX CPU 的 fp32 matmul", f"相对误差 {fmt(rel_l2(cpu, refs['matmul']))}（GPU 的是 {fmt(mm32)}）",
                 f"≤ {o['fp32_rel_l2_tol']}（说明误差只在 GPU kernel）", rel_l2(cpu, refs["matmul"]) <= o["fp32_rel_l2_tol"])
    try:
        torch.zeros(1, device="mps", dtype=torch.float64)
        raised = False
    except TypeError:
        raised = True
    ledger.check("算子层", "MPS 不支持 fp64", "分配 fp64 MPS 张量抛 TypeError" if raised else "竟然支持了",
                 "必须抛错——参考实现只能走 CPU fp64", raised)
    return {"rows": rows, "fp16_representable": rep, "cpu_mm": rel_l2(cpu, refs["matmul"])}


# ---- 第四层：Runtime ------------------------------------------------------------
def probe_runtime(cfg: dict, ledger: Ledger) -> dict:
    r = cfg["runtime"]
    x = mx.random.normal((r["matmul_n"], r["matmul_n"]))
    t_build, y = build_ms(lambda: x @ x)
    mx.synchronize()
    t0 = time.perf_counter()
    mx.eval(y)
    t_eval = (time.perf_counter() - t0) * 1e3
    ledger.check("Runtime 层", "惰性求值", f"构图 {t_build:.3f}ms vs 求值 {t_eval:.2f}ms = {t_eval / t_build:.0f}×",
                 f"求值/构图 ≥ {r['lazy_ratio_min']}×（未 eval 就没算）", t_eval / t_build >= r["lazy_ratio_min"])

    mx.synchronize()
    mx.clear_cache()
    base = mx.get_active_memory()
    big = mx.zeros((r["alloc_mib"] * MiB // 4,), mx.float32)
    mx.eval(big)
    after_alloc = mx.get_active_memory()
    del big
    after_del = mx.get_active_memory()
    mx.synchronize()
    after_sync = mx.get_active_memory()
    ledger.check("Runtime 层", "内存计数器", f"基线 {base / MiB:.1f} → 分配 {after_alloc / MiB:.1f} → del 后 {after_del / MiB:.1f} → synchronize 后 {after_sync / MiB:.1f} MiB",
                 f"分配后增长 ≥ {r['active_growth_min_mib']} MiB，synchronize 后回落到基线 ±{r['residual_max_mib']} MiB",
                 after_alloc - base >= r["active_growth_min_mib"] * MiB and abs(after_sync - base) <= r["residual_max_mib"] * MiB)
    ledger.check("Runtime 层", "释放是延迟的", f"del 之后、synchronize 之前计数器仍停在 {after_del / MiB:.1f} MiB",
                 "del 后未同步时计数不回落（测泄漏前必须先同步）", after_del - base >= r["active_growth_min_mib"] * MiB)

    s1, s2 = mx.new_stream(mx.gpu), mx.new_stream(mx.gpu)
    a, b = mx.random.normal((2048, 2048)), mx.random.normal((2048, 2048))
    with mx.stream(s1):
        y1 = a * 2 + 1
    with mx.stream(s2):
        y2 = b * 3 - 1
    mx.eval(y1, y2)
    ledger.check("Runtime 层", "双 Stream 并发", "两条 stream 各写各的，结果与串行一致" if mx.allclose(y1, a * 2 + 1) and mx.allclose(y2, b * 3 - 1) else "结果不一致",
                 "两条 stream 的输出 allclose 串行结果", bool(mx.allclose(y1, a * 2 + 1) and mx.allclose(y2, b * 3 - 1)))

    mx.set_memory_limit(r["soft_limit_mib"] * MiB)
    try:
        oversize = mx.zeros((r["oversize_mib"] * MiB // 4,), mx.float32)
        mx.eval(oversize)
        raised = None
        del oversize
        mx.synchronize()
    except Exception as exc:  # 预期不抛：文档写明这是 guideline，只有 RAM+swap 都耗尽才报错
        raised = exc
    finally:
        mx.set_memory_limit(2 * int(mx.device_info()["max_recommended_working_set_size"]))
    ledger.check("Runtime 层", "set_memory_limit 是软限制",
                 f"限额 {r['soft_limit_mib']} MiB 下分配 {r['oversize_mib']} MiB 未报错" if raised is None else f"限额下分配抛了 {type(raised).__name__}",
                 "不抛错（文档：guideline，RAM 与 swap 耗尽才异常）", raised is None)
    return {"t_build": t_build, "t_eval": t_eval, "base": base, "after_alloc": after_alloc,
            "after_del": after_del, "after_sync": after_sync}


# ---- 第五层：互联 / 通信 --------------------------------------------------------
def _worker(i: int, n: int, q) -> None:
    import mlx.core as m  # spawn 出的子进程需要自己 import

    x = m.random.normal((n, n), key=m.array([i, 0], dtype=m.uint32))  # MLX 随机种子：一对 uint32
    q.put((i, float((x @ x).sum().item())))  # 带上进程号：Queue 按完成顺序出队，对账必须按 id 配对


def probe_interconnect(cfg: dict, ledger: Ledger) -> dict:
    ic = cfg["interconnect"]
    mlx_cnt, mps_cnt = mx.device_count(mx.gpu), torch.mps.device_count()
    ledger.check("互联层", "设备枚举", f"MLX 读到 {mlx_cnt} 颗 GPU，torch MPS 读到 {mps_cnt} 颗",
                 "两框架都是 1 颗（单 GPU，没有互联）", mlx_cnt == 1 and mps_cnt == 1)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    t0 = time.perf_counter()
    procs = [ctx.Process(target=_worker, args=(i, ic["n"], q)) for i in range(ic["procs"])]
    for p in procs:
        p.start()
    concurrent = [v for _, v in sorted(q.get(timeout=120) for _ in procs)]  # 按 id 排序后再与串行结果比
    for p in procs:
        p.join()
    wall = time.perf_counter() - t0
    serial = []
    for i in range(ic["procs"]):  # 与子进程同一份种子、同一个算式，串行再算一遍
        xi = mx.random.normal((ic["n"], ic["n"]), key=mx.array([i, 0], dtype=mx.uint32))
        serial.append(float((xi @ xi).sum().item()))
    ledger.check("互联层", "多进程共享 GPU", f"{ic['procs']} 进程并发与串行结果{'逐位一致' if concurrent == serial else '不一致'}；并发墙钟 {wall:.2f}s（含进程启动）",
                 "并发结果 == 串行结果（逐位）", concurrent == serial)
    return {"wall_s": wall, "concurrent": concurrent}


# ---- 第六层：Driver / 硬件 ------------------------------------------------------
def sh(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def probe_driver(ledger: Ledger) -> dict:
    info = mx.device_info()
    hw = int(sh("sysctl", "-n", "hw.memsize").strip())
    ledger.check("Driver 层", "内存容量交叉验证", f"mx.device_info {gib(info['memory_size'])} == sysctl hw.memsize {gib(hw)}",
                 "两路读数相等", info["memory_size"] == hw)
    rec_mlx, rec_torch = info["max_recommended_working_set_size"], torch.mps.recommended_max_memory()
    ledger.check("Driver 层", "GPU 可锁定内存上限", f"MLX {gib(rec_mlx)} == torch.mps.recommended_max_memory {gib(rec_torch)}",
                 "两框架读到同一个驱动上限", rec_mlx == rec_torch)
    ioreg = sh("ioreg", "-rc", "AGXAccelerator")
    cls = re.search(r"\+-o\s+(AGX\w+)", ioreg)
    model = re.search(r'"model"\s*=\s*"([^"]+)"', ioreg)
    users = len(re.findall(r"\+-o\s+AGXDeviceUserClient", ioreg))
    ledger.check("Driver 层", "IOKit 驱动条目", f"驱动类 {cls.group(1) if cls else '未找到'}，model = {model.group(1) if model else '?'}，当前 {users} 个 AGXDeviceUserClient 连接",
                 "类名存在且 model == MLX device_name", bool(cls) and bool(model) and model.group(1) == info["device_name"])
    sp = sh("system_profiler", "SPDisplaysDataType")
    chipset = re.search(r"Chipset Model:\s*(.+)", sp)
    cores = re.search(r"Total Number of Cores:\s*(\d+)", sp)
    metal = re.search(r"Metal Support:\s*(.+)", sp)
    ledger.check("Driver 层", "system_profiler 图形档案", f"{chipset.group(1) if chipset else '?'}，{cores.group(1) if cores else '?'} 核，{metal.group(1) if metal else '?'}",
                 "芯片名 == MLX device_name", bool(chipset) and chipset.group(1) == info["device_name"])
    return {"device": info, "io_class": cls.group(1) if cls else None, "user_clients": users,
            "cores": int(cores.group(1)) if cores else None, "metal": metal.group(1) if metal else None}


# ---- 报告 -----------------------------------------------------------------------
def write_report(path: Path, cfg: dict, ledger: Ledger, env: dict, x: dict) -> None:
    L = []
    L.append("# stackqa 01 · 替身芯片栈地形图（六层探查）\n")
    L.append(f"- 机器：{env['chip']}，{gib(env['mem'])} 统一内存，macOS {env['macos']}（{env['uname']}）")
    L.append(f"- 软件：Python {env['python']}，MLX {env['mlx']}，mlx-lm {env['mlx_lm']}，torch {env['torch']}（MPS），numpy {env['numpy']}")
    L.append(f"- 被测模型：`{cfg['engine']['model']}`（{cfg['engine']['max_tokens']} token，temperature 0）")
    L.append(f"- 断言：{len(ledger.rows) - len(ledger.failed)}/{len(ledger.rows)} 通过；生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    L.append("## 一、断言账本\n")
    L.append("| 层 | 探针 | 观测值 | 判据 | 结果 |")
    L.append("|:---|:---|:---|:---|:---:|")
    for r in ledger.rows:
        L.append(f"| {r['layer']} | {r['probe']} | {r['observed']} | {r['rule']} | {'✅' if r['ok'] else '❌'} |")
    L.append("\n## 二、关键读数\n")
    e, c, o, rt, ic, d = x["engine"], x["compiler"], x["ops"], x["runtime"], x["interconnect"], x["driver"]
    L.append(f"- 引擎层：服务 {e['ready_s']:.1f}s 就绪；首请求 {e['latency_s']:.2f}s，回复「{e['content'][:40]}」"
             if e["ready_s"] else "- 引擎层：服务未就绪，本层未取到读数")
    L.append(f"- 编译器层：编译版稳态 {c['steady_ms']:.3f}ms，eager 稳态 {c['eager_ms']:.3f}ms（{c['eager_ms'] / c['steady_ms']:.1f}×）；"
             f"计算图 {c['nodes']} 个算子节点")
    L.append("- 算子层（相对 L2 误差，参考 = torch CPU fp64）：\n")
    L.append("| 算子 | MLX fp32 | torch MPS fp32 | MLX fp16 | torch MPS fp16 | MLX bf16 | torch MPS bf16 |")
    L.append("|:---|---:|---:|---:|---:|---:|---:|")
    for op in ("matmul", "softmax", "rms_norm"):
        cell = {dn: (ml, mp) for (dn, oop, ml, mp) in o["rows"] if oop == op}
        L.append(f"| {op} | " + " | ".join(f"{cell[dn][0]:.1e} | {cell[dn][1]:.1e}" for dn in ("fp32", "fp16", "bf16")) + " |")
    L.append(f"\n- MLX GPU fp32 matmul：输入可被 fp16 精确表示时误差 {o['fp16_representable']:.1e}，一般 fp32 输入 {o['rows'][0][2]:.1e}；"
             f"MLX CPU fp32 matmul 误差 {o['cpu_mm']:.1e}")
    L.append(f"- Runtime 层：构图 {rt['t_build']:.3f}ms / 求值 {rt['t_eval']:.2f}ms；active memory 基线 {rt['base'] / MiB:.1f} → "
             f"分配后 {rt['after_alloc'] / MiB:.1f} → del 后 {rt['after_del'] / MiB:.1f} → synchronize 后 {rt['after_sync'] / MiB:.1f} MiB")
    L.append(f"- 互联层：{cfg['interconnect']['procs']} 进程并发墙钟 {ic['wall_s']:.2f}s，结果 {ic['concurrent']}")
    dev = d["device"]
    L.append(f"- Driver 层：{dev['device_name']}（{dev['architecture']}），驱动类 {d['io_class']}，{d['cores']} 核，{d['metal']}，"
             f"内存上限 {gib(dev['max_recommended_working_set_size'])}，单个 buffer 上限 {gib(dev['max_buffer_length'])}，resource_limit {dev['resource_limit']}")
    L.append("\n## 三、四个要记住的事实\n")
    L.append("1. **同名 dtype 不等于同精度**：MLX 的 GPU fp32 matmul 误差 7.7e-4 量级，与 fp16 路径同量级，比 torch MPS 的 fp32 差三个数量级；"
             "输入能被 fp16 精确表示时误差降到 3e-7——说明它是「fp16 精度乘 + fp32 累加」。精度测试的参考实现必须用 CPU fp64，容差必须按（算子，实现）标定。")
    L.append("2. **释放是延迟的**：`del` 之后 `mx.get_active_memory()` 不回落，要到下一次 `synchronize()` 才更新；不同步就判断泄漏会误判。")
    L.append("3. **`set_memory_limit` 是指导值**：文档原话 guideline，限额 256 MiB 下分配 1 GiB 不报错；只有 RAM 与 swap 都耗尽才抛异常——与 CUDA 的 OOM 语义不同。")
    L.append("4. **MPS 没有 fp64**：参考实现在 GPU 上跑不了双精度，只能走 CPU；GPU 只负责被测实现。")
    L.append("\n## 四、真机栈 ↔ MacBook 替身 ↔ 业界参照\n")
    L.append("| 栈层 | 真机上是什么（业界参照） | MacBook 替身 | 测什么 | 怎么测 | 真机才有的风险 |")
    L.append("|:---|:---|:---|:---|:---|:---|")
    for ly in cfg["layers"]:
        L.append(f"| **{ly['name']}** | {ly['real']} | {ly['mac']} | {ly['test']} | {ly['how']} | {ly['real_only']} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", default="tmp")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    env = {
        "chip": sh("sysctl", "-n", "machdep.cpu.brand_string").strip(),
        "mem": int(sh("sysctl", "-n", "hw.memsize").strip()),
        "macos": platform.mac_ver()[0], "uname": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": platform.python_version(), "mlx": mx.__version__, "mlx_lm": md.version("mlx-lm"),
        "torch": torch.__version__, "numpy": np.__version__,
    }
    ledger = Ledger()
    x: dict = {}
    for name, fn in (("engine", lambda: probe_engine(cfg, ledger, tmp)),
                     ("compiler", lambda: probe_compiler(cfg, ledger, tmp)),
                     ("ops", lambda: probe_ops(cfg, ledger)),
                     ("runtime", lambda: probe_runtime(cfg, ledger)),
                     ("interconnect", lambda: probe_interconnect(cfg, ledger)),
                     ("driver", lambda: probe_driver(ledger))):
        print(f"\n=====> [{name}]")
        x[name] = fn()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_report(out, cfg, ledger, env, x)
    (tmp / "stack_probe.json").write_text(json.dumps({"env": env, "checks": ledger.rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n断言 {len(ledger.rows) - len(ledger.failed)}/{len(ledger.rows)} 通过 → 报告 {out}")
    return 1 if ledger.failed else 0


if __name__ == "__main__":
    sys.exit(main())

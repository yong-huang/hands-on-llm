#!/usr/bin/env python3
"""inventory_probe.py — 实验 01 驱动：被测对象注册表探针。

对 configs/models.yaml 声明的 16 格（6 个模型家族实例 × 3 种引擎）逐格探查：

  1. 注册    格子 id 唯一、权重路径在盘、三个引擎端口空闲——注册表自身的完整性
  2. 就绪    起服务（复用 qa/framework/serving 的启停与就绪探针），记加载耗时与登记的 model id
  3. 确定性  同一 prompt 温度 0 连问两次，输出逐字一致——贪心解码的机器性质，
             是全线「分数可复现」的前提；哪个引擎做不到，注册表当场把它标出来

结论分级：READY（就绪且确定性成立）/ UNSUPPORTED（按预期在加载阶段失败）/
FAIL（违反预期：该起没起、该挂没挂、两次输出不一致）。
--list 只打印注册表，不起任何服务。
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "qa"))

from framework import serving                                             # noqa: E402


def log(*a: object) -> None:
    print(*a, flush=True)


def load_registry(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def disk_gib(path: Path) -> float:
    """权重目录（或 gguf 文件）的磁盘体积，GiB。注册表要给每个对象记账。"""
    p = path.expanduser()
    if p.is_file():
        return p.stat().st_size / 2**30
    total = 0
    for root, _dirs, files in os.walk(p):
        for f in files:
            total += (Path(root) / f).stat().st_size
    return total / 2**30


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def chat_once(base: str, model: str, prompt: str, max_tokens: int, timeout_s: float) -> tuple[str, str]:
    """发一条 chat 请求，返回 (message 规范 JSON, 可读文本)。

    思考型模型（Qwen3 默认开思考、DeepSeek-R1 全程思考）可能把推理放进
    reasoning_content，max_tokens 内甚至还没进入正文——content 字段会缺失。
    确定性比对用整条 message 的规范化 JSON，不挑字段。
    """
    r = httpx.post(f"{base}/v1/chat/completions",
                   json={"model": model, "messages": [{"role": "user", "content": prompt}],
                         "max_tokens": max_tokens, "temperature": 0},
                   timeout=timeout_s)
    r.raise_for_status()
    msg = r.json()["choices"][0]["message"]
    canonical = json.dumps(msg, ensure_ascii=False, sort_keys=True)
    text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
    return canonical, text


def tail(path: Path, n: int = 3) -> str:
    """日志尾 n 行，压成一行——UNSUPPORTED 格的证据就藏在启动日志里。"""
    try:
        lines = [ln.strip() for ln in path.read_text(errors="replace").splitlines() if ln.strip()]
        return " ⏎ ".join(lines[-n:])[:220]
    except OSError:
        return "(无日志)"


def start_cell(cell: dict, ports: dict, timeouts: dict, tmp: Path):
    """按引擎起服务，返回 (进入就绪状态的 Server, 加载秒数)。"""
    eng, port = cell["engine"], ports[cell["engine"]]
    timeout = timeouts[eng]
    t0 = time.perf_counter()
    if eng == "mlx":
        cm = serving.mlx_server(cell["path"], port, log_path=str(tmp / f"{cell['id']}.log"),
                                ready_timeout_s=timeout)
    elif eng == "llama":
        cm = serving.llama_server(cell["path"], port, alias=cell["id"], ready_timeout_s=timeout)
    elif eng == "minivll":
        quant = cell["precision"] if cell["precision"] in ("int8", "int4") else None
        cm = serving.minivll_server(cell["path"], port, quant=quant,
                                    log_path=str(tmp / f"{cell['id']}.log"), ready_timeout_s=timeout)
    else:
        raise ValueError(f"未知 engine: {eng}")
    srv = cm.__enter__()
    return cm, srv, time.perf_counter() - t0


def probe_registry(cells: list[dict], ports: dict) -> list[str]:
    """注册表完整性断言：id 唯一、路径在盘、端口空闲。返回失败原因列表。"""
    problems = []
    ids = [c["id"] for c in cells]
    if len(ids) != len(set(ids)):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        problems.append(f"格子 id 重复: {dup}")
    for c in cells:
        if not Path(c["path"]).expanduser().exists():
            problems.append(f"{c['id']}: 权重路径不存在 {c['path']}")
    for eng, port in ports.items():
        if not port_free(port):
            problems.append(f"{eng} 端口 {port} 被占用（探查会连到别人的服务）")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser(prog="inventory_probe")
    ap.add_argument("--config", default="configs/models.yaml")
    ap.add_argument("--card", required=True, help="数据卡输出路径（md）")
    ap.add_argument("--json", required=True, help="机器可读结果（json）")
    ap.add_argument("--tmp", default="tmp")
    ap.add_argument("--list", action="store_true", help="只打印注册表，不起服务")
    args = ap.parse_args()

    reg = load_registry(HERE / args.config)
    cells, ports, probe_cfg = reg["cells"], reg["ports"], reg["probe"]
    timeouts = probe_cfg["ready_timeout_s"]
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    if args.list:
        log(f"{'格子':<14} {'家族':<9} {'引擎':<8} {'精度':<6} {'预期':<12} 权重")
        for c in cells:
            log(f"{c['id']:<14} {c['family']:<9} {c['engine']:<8} {c['precision']:<6} "
                f"{c['expect']:<12} {c['path']}")
        return

    log(f"被测矩阵 {len(cells)} 格（期望 ready "
        f"{sum(1 for c in cells if c['expect'] == 'ok')} / unsupported "
        f"{sum(1 for c in cells if c['expect'] != 'ok')}），逐格：就绪 → 温度 0 双问 → 确定性比对")

    # ---- 第一组断言：注册表自身 ----
    problems = probe_registry(cells, ports)
    ledger: list[dict] = []
    if problems:
        for p in problems:
            ledger.append({"layer": "注册", "probe": "完整性", "obs": p, "rule": "id 唯一 / 路径在盘 / 端口空闲", "ok": False})
            log(f"  ❌ 注册表完整性：{p}")
    else:
        ledger.append({"layer": "注册", "probe": "完整性", "obs": f"{len(cells)} 格 id 唯一，全部权重在盘，端口 {list(ports.values())} 空闲",
                       "rule": "id 唯一 / 路径在盘 / 端口空闲", "ok": True})
        log("  ✅ 注册表完整性：id 唯一 / 路径在盘 / 端口空闲")

    # ---- 逐格探查 ----
    records: list[dict] = []
    for i, c in enumerate(cells, 1):
        rid, eng, expect = c["id"], c["engine"], c["expect"]
        rec = {k: c[k] for k in ("id", "family", "engine", "precision", "path", "expect", "note")}
        rec["disk_gib"] = round(disk_gib(Path(c["path"])), 2)
        log(f"[{i:>2}/{len(cells)}] {rid}（{eng}/{c['precision']}，{rec['disk_gib']:.1f}GiB）…")
        if expect == "unsupported":
            t0 = time.perf_counter()
            try:
                cm, srv, _ = start_cell(c, ports, timeouts, tmp)
                cm.__exit__(None, None, None)
                rec.update(verdict="FAIL", ready_s=None, detail="预期加载失败，却起成了服务")
            except RuntimeError:
                waited = time.perf_counter() - t0
                reason = f"加载阶段进程退出（{waited:.1f}s，未带病运行）｜日志尾：{tail(tmp / f'{rid}.log')}"
                rec.update(verdict="UNSUPPORTED", ready_s=None, detail=reason)
        else:
            cm = srv = None
            try:
                cm, srv, ready_s = start_cell(c, ports, timeouts, tmp)
                can1, text1 = chat_once(srv.base, srv.model, probe_cfg["prompt"], probe_cfg["max_tokens"], 180)
                can2, _text2 = chat_once(srv.base, srv.model, probe_cfg["prompt"], probe_cfg["max_tokens"], 180)
                same = can1 == can2
                rec.update(verdict="READY" if same else "FAIL", ready_s=round(ready_s, 1),
                           model_id=srv.model, snippet=text1[:60].replace("\n", " "),
                           detail="两次温度 0 输出逐字一致" if same else
                                  f"两次输出不一致：A={text1[:40]!r} B={_text2[:40]!r}")
            except (RuntimeError, httpx.HTTPError, KeyError, ValueError) as e:
                rec.update(verdict="FAIL", ready_s=None, detail=f"{type(e).__name__}: {e}")
            finally:
                if cm is not None:
                    cm.__exit__(None, None, None)
        mark = {"READY": "✅", "UNSUPPORTED": "✅", "FAIL": "❌"}[rec["verdict"]]
        obs = (f"就绪 {rec['ready_s']}s｜{rec['detail']}" if rec.get("ready_s") is not None
               else rec["detail"])
        ledger.append({"layer": c["family"], "probe": f"{rid}（{eng}/{c['precision']}）",
                       "obs": obs, "rule": f"预期 {expect}", "ok": rec["verdict"] != "FAIL"})
        log(f"       {mark} {rec['verdict']}：{obs[:110]}")
        records.append(rec)

    # ---- 汇总与数据卡 ----
    n_ready = sum(1 for r in records if r["verdict"] == "READY")
    n_unsup = sum(1 for r in records if r["verdict"] == "UNSUPPORTED")
    n_fail = sum(1 for r in records if r["verdict"] == "FAIL")
    all_ok = n_fail == 0

    def ver(pkg: str) -> str:
        try:
            return md.version(pkg)
        except Exception:
            return "?"

    macos = platform.mac_ver()[0] or platform.platform()
    lines = [
        "# eval 01 · 评测对象目录（16 格注册表探针）",
        "",
        f"- 机器：{platform.machine()}，macOS {macos}；Python {sys.version.split()[0]}",
        f"- 软件：MLX {ver('mlx')}，mlx-lm {ver('mlx-lm')}，torch {ver('torch')}，httpx {ver('httpx')}",
        f"- 注册表：eval/01_model_inventory/configs/models.yaml（{len(cells)} 格 = "
        f"{len({c['family'] for c in cells})} 家族 · "
        f"{len({c['path'] for c in cells})} 个权重实例 × 3 引擎，0.6B 小杯全交叉）",
        f"- 口径：温度 {probe_cfg['temperature']}、max_tokens {probe_cfg['max_tokens']}、双问逐字比对",
        f"- 结论：READY {n_ready}｜UNSUPPORTED {n_unsup}｜FAIL {n_fail}；"
        f"生成时间 {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "## 一、断言账本",
        "",
        "| 层 | 探针 | 观测值 | 判据 | 结果 |",
        "|:---|:---|:---|:---|:---:|",
    ]
    for r in ledger:
        lines.append(f"| {r['layer']} | {r['probe']} | {r['obs']} | {r['rule']} | "
                     f"{'✅' if r['ok'] else '❌'} |")
    lines += [
        "",
        "## 二、注册表总表",
        "",
        "| 格 | 家族 | 引擎 | 精度 | 体积 GiB | 就绪 s | 结论 | 备注 |",
        "|:---|:---|:---|:---|---:|---:|:---:|:---|",
    ]
    for r in records:
        lines.append(f"| {r['id']} | {r['family']} | {r['engine']} | {r['precision']} | "
                     f"{r['disk_gib']} | {r['ready_s'] if r['ready_s'] is not None else '—'} | "
                     f"{r['verdict']} | {r['note']} |")
    lines += [
        "",
        "## 三、怎么读这张卡",
        "- READY = 服务就绪且温度 0 双问逐字一致：这格可以被后续实验放心引用。",
        "- UNSUPPORTED = 按预期在加载阶段失败（minivll 只映射 Qwen3 dense 架构），失败方式本身就是断言。",
        "- FAIL = 违反预期（该起没起 / 该挂没挂 / 两次输出不一致），先修再评。",
        "- 后续实验从 configs/models.yaml 取被测对象，不写死路径；机器可读结果在 tmp/inventory.json。",
    ]
    card_path = Path(args.card)
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text("\n".join(lines) + "\n")
    Path(args.json).write_text(json.dumps(
        {"records": records, "ledger": ledger,
         "summary": {"ready": n_ready, "unsupported": n_unsup, "fail": n_fail}}, ensure_ascii=False, indent=1))

    log(f"\n结论：READY {n_ready} / UNSUPPORTED {n_unsup} / FAIL {n_fail} → {card_path}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

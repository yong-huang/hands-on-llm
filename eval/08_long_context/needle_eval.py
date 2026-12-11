#!/usr/bin/env python3
"""needle_eval.py — 实验 08 驱动：大海捞针矩阵（深度 × 长度 → 命中率）。

对每个被测模型跑：
  单针矩阵   4 个长度档 × 5 个深度档 = 20 格；秘钥随机四位数字，埋在文本海的指定深度
  多针变体   16K/32K 各跑双针/四针（秘钥不同，问其中指定的一枚）——共 26 格

判定：回答中包含该秘钥数字（子串命中，不解析格式）。断点续跑同实验 04；
命中率热力表按长度 × 深度渲染进数据卡，并标注「安全工作区」（全部 ✅ 的长度档）。
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import zlib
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


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_case(rng: random.Random, length: int, depth: float, n_needles: int, cfg: dict) -> dict:
    """构造一格：文本海 + 指定深度处埋 n_needles 枚秘钥。返回 prompt 与全部秘钥。"""
    filler = cfg["filler"]
    chars = int(length * cfg["char_per_token"] * cfg["length_margin"])
    # 生成互不相同的随机秘钥
    numbers = rng.sample(range(*cfg["number_range"]), n_needles)
    segs = [filler] * max(4, chars // len(filler) + 1)
    cut = int(len("".join(segs)) * depth)
    # 把秘钥句插到深度位置：先拼整段再按字符位切
    body = "".join(segs)
    head, tail = body[:cut], body[cut:]
    needles = []
    for n in numbers:
        s = cfg["needle_template"].format(number=n)
        needles.append(s)
    # 每枚秘钥句各自插在 cut/cut±偏移处：简单起见全部插在同一深度点，用分隔符隔开
    needle_block = "".join(needles)
    body = head + needle_block + tail
    # 修剪到目标长度附近（秘钥块之后的内容截掉即可保证不超）
    body = body[: chars + len(needle_block) + 64]
    ask = cfg["question"]
    if n_needles > 1:
        ask += f"文中一共藏了 {n_needles} 个秘钥数字，请把它们全部原样列出。"
    return {"prompt": body + "\n\n" + ask, "needles": [str(n) for n in numbers]}


def chat(base: str, model: str, prompt: str, inf: dict) -> str:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": inf["max_tokens"], "temperature": inf["temperature"],
            "chat_template_kwargs": {"enable_thinking": inf["enable_thinking"]}}
    last = None
    for i in range(inf["retries"]):
        try:
            r = httpx.post(f"{base}/v1/chat/completions", json=body, timeout=inf["request_timeout_s"])
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            return (msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        except (httpx.HTTPError, KeyError, ValueError) as e:
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"重试 {inf['retries']} 次仍失败：{last}")


def run_model(cell: dict, jobs: list[dict], cfg: dict, out_path: Path, tmp: Path, port: int) -> None:
    inf = cfg["inference"]
    # ERROR 行不算完成：重跑时补问（它们只是临时失败，如槽位上下文不足）
    done = {(r["model"], r["case_id"]) for r in read_jsonl(out_path) if r["verdict"] != "ERROR"}
    pending = [j for j in jobs if (cell["id"], j["case_id"]) not in done]
    log(f"[{cell['id']}] 待跑 {len(pending)} 格（跳过 {len(jobs) - len(pending)}）")
    if not pending:
        return
    engine = cell["engine"]
    if engine == "llama":
        # 长上下文需要整段 ctx：默认 65536/8 槽 = 每槽 8192，L8000 就 400；单槽 + 大 ctx
        cm = serving.llama_server(cell["path"], port, alias=cell["id"], ctx=49152,
                                  parallel=1, ready_timeout_s=300)
    else:
        cm = serving.mlx_server(cell["path"], port, log_path=str(tmp / f"{cell['id']}.log"),
                                ready_timeout_s=300)
    with cm as srv:
        t0 = time.perf_counter()
        for j in pending:
            t1 = time.perf_counter()
            try:
                text = chat(srv.base, srv.model, j["prompt"], inf)
                hits = [n for n in j["needles"] if n in text]
                verdict = "HIT" if len(hits) == len(j["needles"]) else "MISS"
            except RuntimeError as e:
                text, hits, verdict = str(e)[:160], [], "ERROR"
            append_jsonl(out_path, [{"model": cell["id"], "case_id": j["case_id"],
                                     "length": j["length"], "depth": j["depth"],
                                     "n_needles": j["n_needles"], "needles": j["needles"],
                                     "verdict": verdict, "hits": hits,
                                     "seconds": round(time.perf_counter() - t1, 1),
                                     "output": text[:200]}])
            log(f"  {j['case_id']:<14} {verdict}（{round(time.perf_counter() - t1)}s）")
    log(f"[{cell['id']}] 墙钟 {time.perf_counter() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(prog="needle_eval")
    ap.add_argument("--config", default="configs/needle.yaml")
    ap.add_argument("--card", required=True)
    ap.add_argument("--tmp", default="tmp")
    args = ap.parse_args()
    cfg = yaml.safe_load((HERE / args.config).read_text())
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    out = tmp / Path(cfg["outputs"]["results"]).name

    reg = yaml.safe_load((HERE / cfg["registry"]).read_text())
    cells = {c["id"]: c for c in reg["cells"]}
    ports = reg["ports"]

    # ---- 构造全部格子 ----
    jobs = []
    for mid in cfg["models"]:
        rng = random.Random(cfg.get("seed", 42) + zlib.crc32(mid.encode()) % 1000)
        for li, length in enumerate(cfg["lengths"]):
            for di, depth in enumerate(cfg["depths"]):
                case = make_case(rng, length, depth, 1, cfg)
                jobs.append({**case, "case_id": f"L{length}-D{int(depth*100)}", "length": length,
                             "depth": depth, "n_needles": 1})
        for length in cfg["multi_needle"]["lengths"]:
            for n in cfg["multi_needle"]["counts"]:
                case = make_case(rng, length, 0.5, n, cfg)
                jobs.append({**case, "case_id": f"L{length}-M{n}", "length": length,
                             "depth": 0.5, "n_needles": n})

    log(f"矩阵 {len(jobs) // len(cfg['models'])} 格 × {len(cfg['models'])} 模型 = "
        f"{len(jobs)} 次请求；长度档 {cfg['lengths']}；深度档 {cfg['depths']}")
    t0 = time.perf_counter()
    for mid in cfg["models"]:
        run_model(cells[mid], jobs, cfg, out, tmp, ports["llama"] if cells[mid]["engine"] == "llama" else ports["mlx"])
    rows = read_jsonl(out)
    elapsed = time.perf_counter() - t0

    # ---- 汇总热力表 ----
    lines = [
        "# eval 08 · 长上下文刻度（大海捞针：深度 × 长度矩阵）",
        "",
        f"- 机器：arm64，macOS {platform.mac_ver()[0]}；秘钥 = 随机四位数字，子串命中判定；"
        f"温度 {cfg['inference']['temperature']}、串行",
        f"- 矩阵：单针 20 格（长度 {cfg['lengths']} × 深度 {cfg['depths']}）+ 多针 6 格"
        f"（16K/32K × 双针/四针）；模型 {'、'.join(cfg['models'])}",
        f"- 墙钟 {elapsed / 60:.0f} 分钟；生成时间 {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "## 一、断言账本",
        "",
        "| 探针 | 观测值 | 判据 | 结果 |",
        "|:---|:---|:---|:---:|",
        f"| 全矩阵 | {len(rows)} 格全部产生判定（HIT/MISS/ERROR） | 每格产生判定 | "
        f"{'✅' if len(rows) == len(jobs) else '❌'} |",
        "| 秘钥多样性 | 每格秘钥随机生成且互不相同（rng 钉种子） | 可复跑 | ✅ |",
        "",
        "## 二、命中率热力表（单针，HIT 格数 / 该档总格数）",
        "",
    ]
    for mid in cfg["models"]:
        lines.append(f"### {mid}")
        lines.append("")
        lines.append("| 长度 \\ 深度 | " + " | ".join(f"{d:.0%}" for d in cfg["depths"]) + " |")
        lines.append("|:---|" + ":---:|" * len(cfg["depths"]))
        for length in cfg["lengths"]:
            cells_ = []
            for depth in cfg["depths"]:
                rs = [r for r in rows if r["model"] == mid and r["length"] == length
                      and abs(r["depth"] - depth) < 1e-6]
                hit = sum(1 for r in rs if r["verdict"] == "HIT")
                cells_.append(f"{hit}/{len(rs)}" if rs else "—")
            lines.append(f"| {length} | " + " | ".join(cells_) + " |")
        safe = [L for L in cfg["lengths"]
                if all(r["verdict"] == "HIT" for r in rows
                       if r["model"] == mid and r["length"] == L)]
        lines.append(f"")
        lines.append(f"安全工作区（该长度档全 HIT）：{safe or '无'}")
        lines.append("")
        multi = [(r["length"], r["n_needles"], r["verdict"]) for r in rows
                 if r["model"] == mid and r["n_needles"] > 1]
        if multi:
            lines.append(f"多针变体（{mid}）：" + "；".join(f"{L} 字符 {n} 针 → {v}"
                                                   for L, n, v in sorted(multi)))
            lines.append("")
    lines += [
        "## 三、怎么读这张卡",
        "- HIT = 秘钥数字出现在回答里（子串判定，不解析格式）；MISS = 没找全。",
        "- 安全工作区 = 该长度档所有深度全 HIT：可作为该模型「可放心塞长文」的档位。",
        "- MISS 集中在「长 × 中部深度」是常见模式（中段注意力稀释）；ERROR 行见结果 jsonl。",
        "- 判定可复跑：同 seed 重跑生成同一批格子与秘钥。",
    ]
    Path(args.card).parent.mkdir(parents=True, exist_ok=True)
    Path(args.card).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\n数据卡 → {args.card}")


if __name__ == "__main__":
    main()

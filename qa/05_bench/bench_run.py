"""bench_run.py — 实验 05 驱动：mock 标定 → 真服务预热 → ISL × OSL × 并发矩阵 → 流式 / 非流式对照 → 数据卡。

标定先证明「尺子是准的」：对节拍固定的 mock 服务测出来的 TTFT / TPOT / ITL 必须等于设定值（误差 < 5%），
再去测真服务。否则基准数字没法解释——慢的是服务还是量法，分不清。
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.metadata as md
import json
import platform
import sys
import time
from pathlib import Path

import mlx.core as mx
import torch
import yaml
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from framework.bench import Request, build_prompt, run_group   # noqa: E402
from framework.serving import mlx_server, mock_server          # noqa: E402


class Nonces:
    """全局递增的请求编号：每个 prompt 的开头都不一样，避免命中服务端的前缀缓存。"""

    def __init__(self, start: int = 10_000) -> None:
        self.n = start

    def next(self) -> int:
        self.n += 1
        return self.n


def calibrate(cfg: dict, nonces: Nonces) -> tuple[list[dict], bool]:
    m = cfg["mock"]
    rows, ok = [], True
    with mock_server(m["port"], m["ttft_ms"], m["itl_ms"]) as srv:
        base = srv.base
        asyncio.run(run_group(base, "mock-echo", [Request(f"编号 {nonces.next()} 预热", 0, m["tokens"])], 1))   # 丢掉 mock 的首个请求（冷启动）
        for conc, n in ((1, 5), (4, 8)):
            reqs = [Request(f"编号 {nonces.next()} 标定", 0, m["tokens"]) for _ in range(n)]
            s, _ = asyncio.run(run_group(base, "mock-echo", reqs, conc))
            row = {"concurrency": conc, "n": n, "ttft_ms": s["ttft"]["p50"] * 1e3, "tpot_ms": s["tpot"]["mean"] * 1e3,
                   "itl_p50_ms": s["itl"]["p50"] * 1e3, "itl_p99_ms": s["itl"]["p99"] * 1e3,
                   "ttft_err": abs(s["ttft"]["p50"] * 1e3 - m["ttft_ms"]) / m["ttft_ms"],
                   "tpot_err": abs(s["tpot"]["mean"] * 1e3 - m["itl_ms"]) / m["itl_ms"],
                   "itl_err": abs(s["itl"]["p50"] * 1e3 - m["itl_ms"]) / m["itl_ms"]}
            row["ok"] = max(row["ttft_err"], row["tpot_err"], row["itl_err"]) < m["tolerance"]
            ok &= row["ok"]
            rows.append(row)
            print(f"  并发 {conc}：TTFT {row['ttft_ms']:.1f}ms（偏差 {row['ttft_err']:.1%}） TPOT {row['tpot_ms']:.2f}ms（{row['tpot_err']:.1%}） "
                  f"ITL p50 {row['itl_p50_ms']:.2f}ms（{row['itl_err']:.1%}）{'✅' if row['ok'] else '❌'}")
    return rows, ok


def matrix(cfg: dict, tok, base: str, model: str, nonces: Nonces) -> list[dict]:
    mc, filler, out = cfg["matrix"], cfg["filler"], []
    for isl in mc["isl"]:
        for osl in mc["osl"]:
            for conc in mc["concurrency"]:
                reqs = []
                for _ in range(mc["requests_per_group"]):
                    nonce = nonces.next()
                    prompt, ptok = build_prompt(tok, isl, nonce, filler)
                    reqs.append(Request(prompt, ptok, osl))
                t0 = time.perf_counter()
                s, _ = asyncio.run(run_group(base, model, reqs, conc, tok))
                s.update(isl=isl, osl=osl, concurrency=conc, prompt_tokens=reqs[0].prompt_tokens, wall=time.perf_counter() - t0)
                out.append(s)
                print(f"  ISL {isl:4d} OSL {osl:3d} 并发 {conc}: {s['completed']}/{s['total']} 完成，输出均 {s['output_tokens_mean']:.0f} tok"
                      + (f"，失败 {s['total'] - s['completed']}" if s['total'] != s['completed'] else "") + " | "
                      f"TTFT p50 {s['ttft']['p50'] * 1e3:.0f}ms p99 {s['ttft']['p99'] * 1e3:.0f}ms | TPOT p50 {s['tpot']['p50'] * 1e3:.1f}ms | "
                      f"输出 {s['output_throughput']:.0f} tok/s | {s['wall']:.0f}s")
    return out


def nonstream_compare(cfg: dict, tok, base: str, model: str, nonces: Nonces) -> dict:
    """同一负载下 流式 → 非流式 → 再流式（A-B-A）：第三轮用来区分"模式差异"和"先后顺序差异"（热状态、缓存）。"""
    ns, filler, out = cfg["nonstream_compare"], cfg["filler"], {}
    for key, mode in (("stream", True), ("nonstream", False), ("stream_again", True)):
        reqs = []
        for _ in range(ns["requests"]):
            prompt, ptok = build_prompt(tok, ns["isl"], nonces.next(), filler)   # 每轮都用不同的 prompt，避免前缀缓存
            reqs.append(Request(prompt, ptok, ns["osl"]))
        s, _ = asyncio.run(run_group(base, model, reqs, ns["concurrency"], tok, stream=mode))
        out[key] = s
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--tmp", default="tmp")
    ap.add_argument("--only", choices=("calibrate", "nonstream", "all"), default="all")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    base_dir = Path(args.config).resolve().parent.parent
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    print("=====> [calibrate] mock 标定：首 token 200ms、其后每 100ms 一个 token")
    calib, calib_ok = calibrate(cfg, Nonces())
    if not calib_ok:
        print("标定未通过：基准工具测得的节拍与设定值偏差 ≥ 5%，先修工具再测真服务", file=sys.stderr)
        return 1
    if args.only == "calibrate":
        return 0
    nonces = Nonces()
    tok = AutoTokenizer.from_pretrained(str(Path(cfg["server"]["tokenizer"]).expanduser()))
    with mlx_server(cfg["server"]["model"], cfg["server"]["port"], log_path=str(tmp / "mlx_server.log")) as srv:
        base, model = srv.base, srv.model
        print("=====> [warmup] 真服务预热（不计入）：每种输入长度各打一次 + 一组 8 并发", flush=True)
        warm = [Request(*build_prompt(tok, isl, nonces.next(), cfg["filler"]), 8) for isl in cfg["matrix"]["isl"]]
        asyncio.run(run_group(base, model, warm, 1, tok))
        warm = [Request(*build_prompt(tok, cfg["matrix"]["isl"][-1], nonces.next(), cfg["filler"]), 8) for _ in range(8)]
        asyncio.run(run_group(base, model, warm, 8, tok))
        if args.only != "nonstream":
            print("=====> [matrix] ISL × OSL × 并发")
            mat = matrix(cfg, tok, base, model, nonces)
        print("=====> [nonstream] 流式 → 非流式 → 再流式")
        ns = nonstream_compare(cfg, tok, base, model, nonces)
        if args.only == "nonstream":
            for k, v in ns.items():
                print(f"  {k:12s} E2E p50 {v['e2e']['p50']:.2f}s p99 {v['e2e']['p99']:.2f}s | 输出 {v['output_throughput']:.0f} tok/s | "
                      f"TTFT p50 {v['ttft']['p50'] * 1e3:.0f}ms | TPOT p50 {v['tpot']['p50'] * 1e3:.1f}ms")
            return 0
    card = (base_dir / cfg["outputs"]["card"]).resolve()
    secs = time.perf_counter() - t_start
    write_card(card, cfg, calib, mat, ns, secs)
    (tmp / "bench.json").write_text(json.dumps({"calibrate": calib, "matrix": mat, "nonstream": ns}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n标定 {'通过' if calib_ok else '未通过'}，矩阵 {len(mat)} 组 × {cfg['matrix']['requests_per_group']} 请求，耗时 {secs / 60:.1f} 分钟 → {card}")
    return 0


def write_card(path: Path, cfg: dict, calib: list[dict], mat: list[dict], ns: dict, secs: float) -> None:
    L = ["# stackqa 05 · LLM 推理基准卡（TTFT / TPOT / ITL / E2E / 吞吐）\n",
         f"- 机器：{platform.machine()}，macOS {platform.mac_ver()[0]}；MLX {mx.__version__}，mlx-lm {md.version('mlx-lm')}，"
         f"torch {torch.__version__}，transformers {md.version('transformers')}",
         f"- 被测服务：mlx_lm.server + `{cfg['server']['model']}`，走 `/v1/completions` 原始文本续写接口（数数列表的 prompt 能稳定跑到 max_tokens）；"
         f"每组 {cfg['matrix']['requests_per_group']} 请求，闭环并发；预热（每种输入长度 1 次 + 一组 8 并发）不计入；"
         f"耗时 {secs / 60:.1f} 分钟；生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
         "## 一、指标定义与打点位置（与 vLLM `vllm bench serve` 同口径）\n",
         "| 指标 | 公式 | 打点位置 |", "|:---|:---|:---|",
         "| TTFT | 首 token 时刻 − t0 | 第一个带非空文本的 chunk 到达；t0 在拿到并发名额之后、发出请求之前 |",
         "| TPOT | (E2E − TTFT) / (输出 token 数 − 1) | 输出 token 数 ≤ 1 的请求不计入 |",
         "| ITL | 相邻两个带文本 chunk 的时间差 | 全部请求的间隔合在一起取分位数 |",
         "| E2E | 末 token 时刻 − t0 | 最后一个带文本的 chunk；只带 finish_reason 的空 chunk 不算 |",
         "| 吞吐 | 请求数 / 时长；输出 token 总数 / 时长 | 从发出第一个请求到全部返回 |",
         "",
         "输出 token 数：流式响应没有 usage，用分词器对拼好的文本重新分词来数。每个 prompt 开头带唯一编号——"
         "mlx_lm.server 有前缀缓存，重复前缀会让 prefill 被整段跳过。\n",
         "失败请求（HTTP 非 200 或网络异常）：" + (\
             "无" if not any(g["errors"] for g in mat) else "；".join(\
                 f"ISL {g['isl']}/OSL {g['osl']}/并发 {g['concurrency']}：{k} × {v}" for g in mat for k, v in g["errors"].items())) + "\n",
         "## 二、mock 标定（设定：首 token 200ms，其后每 100ms 一个 token）\n",
         "| 并发 | 请求数 | TTFT p50 (ms) | 偏差 | TPOT (ms) | 偏差 | ITL p50 (ms) | 偏差 | ITL p99 (ms) | 结论 |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"]
    for r in calib:
        L.append(f"| {r['concurrency']} | {r['n']} | {r['ttft_ms']:.1f} | {r['ttft_err']:.1%} | {r['tpot_ms']:.2f} | {r['tpot_err']:.1%} | "
                 f"{r['itl_p50_ms']:.2f} | {r['itl_err']:.1%} | {r['itl_p99_ms']:.2f} | {'✅' if r['ok'] else '❌'} |")
    L += ["\n## 三、真服务矩阵\n",
          "| ISL | OSL | 并发 | 完成 | 实际输出 (tok) | 跑满 length | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | ITL p99 (ms) | E2E p50 / p99 (s) | 请求/s | 输出 tok/s |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in mat:
        L.append(f"| {s['isl']} | {s['osl']} | {s['concurrency']} | {s['completed']}/{s['total']} | {s['output_tokens_mean']:.0f} | {s['finished_by_length']} | "
                 f"{s['ttft']['p50'] * 1e3:.0f} / {s['ttft']['p99'] * 1e3:.0f} | {s['tpot']['p50'] * 1e3:.1f} / {s['tpot']['p99'] * 1e3:.1f} | "
                 f"{s['itl']['p99'] * 1e3:.1f} | {s['e2e']['p50']:.2f} / {s['e2e']['p99']:.2f} | {s['request_throughput']:.2f} | {s['output_throughput']:.0f} |")
    a, b, c = ns["stream"], ns["nonstream"], ns["stream_again"]
    nc = cfg["nonstream_compare"]
    L += [f"\n## 四、流式 vs 非流式（同一负载：ISL {nc['isl']}，OSL {nc['osl']}，并发 {nc['concurrency']}，各 {nc['requests']} 请求；顺序 流式 → 非流式 → 再流式）\n",
          "| 模式 | E2E p50 (s) | E2E p99 (s) | 输出 tok/s | TTFT p50 (ms) / TPOT p50 (ms) |", "|:---|---:|---:|---:|:---|",
          f"| 流式（第 1 轮） | {a['e2e']['p50']:.2f} | {a['e2e']['p99']:.2f} | {a['output_throughput']:.0f} | {a['ttft']['p50'] * 1e3:.0f} / {a['tpot']['p50'] * 1e3:.1f} |",
          f"| 非流式 | {b['e2e']['p50']:.2f} | {b['e2e']['p99']:.2f} | {b['output_throughput']:.0f} | 测不到（只有整段返回的那一刻） |",
          f"| 流式（第 2 轮） | {c['e2e']['p50']:.2f} | {c['e2e']['p99']:.2f} | {c['output_throughput']:.0f} | {c['ttft']['p50'] * 1e3:.0f} / {c['tpot']['p50'] * 1e3:.1f} |",
          "", "第 3 行是对照组：两轮流式的数字接近，说明第 1 轮与第 2 轮的差是「模式差异」而不是「先后顺序差异」（热状态、缓存）。\n",
          "客户端直连（`trust_env=False`）：httpx 默认会读系统代理设置，回环请求也会被送进 127.0.0.1:7890 的代理，多一跳且偶发 502。\n"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

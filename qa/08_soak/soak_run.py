"""soak_run.py — 实验 08 驱动：mock 泄漏检出 → 故障注入（kill -9 / 畸形请求 / 超长输入 / 流式中途断开）→ 长稳。

长稳的负载波形是「稳定 4 并发 → 突发 16 并发」交替；每个时间片结束采一次 RSS / 句柄 / 热状态；
每隔一段时间跑固定的 20 条 prompt 做贪心续写，与首轮输出逐字符比对，看输出质量有没有漂移。
四个判据：错误率、RSS 斜率（泄漏）、质量一致率、首尾 TTFT 漂移。
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.metadata as md
import json
import os
import platform
import signal
import sys
import time
from pathlib import Path

import httpx
import mlx.core as mx
import torch
import yaml
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from framework.bench import Request, build_prompt, run_group                   # noqa: E402
from framework.serving import mlx_server, mock_server, port_free               # noqa: E402
from framework.soak import Soak, fd_count, leak_verdict, rss_mb                # noqa: E402
from framework import localhttp


def leak_experiment(cfg: dict) -> dict:
    """mock 服务每个请求留住 mb_per_request：带泄漏与不带泄漏各跑一段，比较 RSS 斜率。"""
    lc = cfg["leak"]
    out = {}
    for name, leak_mb in (("control", 0.0), ("leaky", lc["mb_per_request"])):
        with mock_server(lc["port"], lc["ttft_ms"], lc["itl_ms"], leak_mb=leak_mb) as srv:
            samples, alarm_s = [], None
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < lc["max_s"]:
                reqs = [Request(f"编号 {int(time.time() * 1000)}-{i}", 0, lc["tokens"], kind="completion") for i in range(8)]
                asyncio.run(run_group(srv.base, srv.model, reqs, 4))
                samples.append({"t": time.perf_counter() - t0, "rss_mb": rss_mb(srv.pid)})
                if alarm_s is None and len(samples) >= 6 and leak_verdict(samples)["leak"]:
                    alarm_s = samples[-1]["t"]
            v = leak_verdict(samples)
            v.update(alarm_s=alarm_s, samples=len(samples), rss_first=samples[0]["rss_mb"], rss_last=samples[-1]["rss_mb"])
            out[name] = v
            print(f"  {name:7s}: RSS {samples[0]['rss_mb']:.0f} → {samples[-1]['rss_mb']:.0f} MB，斜率 {v['slope_mb_per_h']:+.0f} MB/h，R² {v['r2']:.3f}，"
                  f"{'报警于 ' + f'{alarm_s:.0f}s' if alarm_s is not None else '未报警'}")
    out["detected"] = out["leaky"]["leak"] and out["leaky"]["alarm_s"] is not None and out["leaky"]["alarm_s"] <= 1800
    return out


def malformed_bodies(model: str, filler: str, n: int) -> list[dict | bytes]:
    good = {"model": model, "messages": [{"role": "user", "content": "你好"}], "max_tokens": 8}
    variants: list[dict | bytes] = [
        {}, b"{not json", {"model": model}, {"model": model, "messages": "不是列表"},
        {"model": model, "messages": [{"role": "user"}]}, {**good, "max_tokens": -5}, {**good, "max_tokens": 10 ** 9},
        {"model": "不存在的模型", "messages": good["messages"]}, {**good, "temperature": "很高"}, {**good, "stream": "yes"},
        {"model": model, "messages": [{"role": "机器人", "content": "hi"}]}, {**good, "messages": [{"role": "user", "content": 123}]},
        {"model": model, "prompt": None}, {"model": model, "prompt": ""}, {"model": model, "messages": []},
        {**good, "tools": "坏的"}, {**good, "messages": [{"role": "user", "content": filler * 300}]},
        # ↑ 怪消息类型里只放「几千 token」量级：够触发模板 / 截断路径，又不至于让服务端算几分钟；
        #   真正的超长输入由 (b) 段专门测（16000 token，一次）
        {**good, "messages": [{"role": "assistant"}, {"role": "user", "content": "hi"}]},
    ]
    return [variants[i % len(variants)] for i in range(n)]


def fault_injection(cfg: dict, tok, log_path: str) -> dict:
    sc, fc = cfg["server"], cfg["faults"]
    filler = cfg["filler"]
    out = {}
    with mlx_server(sc["model"], sc["port"], log_path=log_path) as srv:
        async def warm():
            p, n = build_prompt(tok, 64, 950_000, filler)
            await run_group(srv.base, srv.model, [Request(p, n, 8)], 1, tok)
        asyncio.run(warm())
        # (a) 畸形请求：应当得到 4xx，不该 5xx，更不该断连
        codes: dict[int, int] = {}
        for body in malformed_bodies(srv.model, filler, fc["malformed"]):
            try:
                r = localhttp.post(srv.base + "/v1/chat/completions", json=body, timeout=60) if not isinstance(body, bytes) else \
                    localhttp.post(srv.base + "/v1/chat/completions", content=body, headers={"content-type": "application/json"}, timeout=60)
                codes[r.status_code] = codes.get(r.status_code, 0) + 1
            except httpx.HTTPError as exc:
                codes[-1] = codes.get(-1, 0) + 1
                out.setdefault("conn_errors", []).append(type(exc).__name__)
        out["malformed_codes"] = codes
        # (b) 超长输入
        p, n = build_prompt(tok, fc["long_isl"], 950_001, filler)
        try:
            r = localhttp.post(srv.base + "/v1/chat/completions", json={"model": srv.model, "messages": [{"role": "user", "content": p}],
                                                                    "max_tokens": 8}, timeout=300)
            out["long_context"] = {"isl": n, "status": r.status_code}
        except httpx.HTTPError as exc:
            out["long_context"] = {"isl": n, "status": -1, "error": type(exc).__name__}
        # (c) 流式中途断开：读到第一个 chunk 就关连接
        aborted = 0
        body = {"model": srv.model, "prompt": p[-2000:], "max_tokens": 256, "temperature": 0, "stream": True}
        for _ in range(fc["aborts"]):
            try:
                with localhttp.client(60) as c, c.stream("POST", srv.base + "/v1/completions", json=body) as r:
                    for _ in r.iter_lines():
                        aborted += 1
                        break
            except httpx.HTTPError:
                pass
        out["aborted_streams"] = aborted
        alive = localhttp.get(srv.base + "/v1/models", timeout=10).status_code == 200
        s, _ = asyncio.run(run_group(srv.base, srv.model, [Request(*build_prompt(tok, 64, 950_002, filler), 8)], 1, tok))
        out["alive_after"] = bool(alive and s["completed"] == 1)
        out["fds_after"] = fd_count(srv.pid)
    # (d) kill -9 后拉起：记录从被杀到下一个请求成功的时间（守护逻辑就是这个「再起一个」）
    with mlx_server(sc["model"], sc["port"], log_path=log_path) as srv:
        p, n = build_prompt(tok, 64, 950_003, filler)
        asyncio.run(run_group(srv.base, srv.model, [Request(p, n, 8)], 1, tok))
        t_kill = time.perf_counter()
        os.kill(srv.pid, signal.SIGKILL)
    t_wait = time.perf_counter()
    while not port_free("127.0.0.1", sc["port"]):
        if time.perf_counter() - t_wait > 20:      # 死等会让故障注入挂死：SIGKILL 后端口最多滞后几秒
            out["recovery_s"] = float("nan")
            out["recovery_ok"] = False
            print("  kill -9 后端口 20s 未释放（子进程残留），本段记失败", flush=True)
            out["ok"] = False
            return out
        time.sleep(0.1)
    with mlx_server(sc["model"], sc["port"], log_path=log_path) as srv:
        p, n = build_prompt(tok, 64, 950_004, filler)
        s, _ = asyncio.run(run_group(srv.base, srv.model, [Request(p, n, 8)], 1, tok))
        out["recovery_s"] = time.perf_counter() - t_kill
        out["recovery_ok"] = s["completed"] == 1
    print(f"  畸形请求 {fc['malformed']} 条：状态码分布 {out['malformed_codes']}；超长输入 ISL {out['long_context']['isl']} → {out['long_context']['status']}；"
          f"断流 {aborted} 次后服务{'仍' if out['alive_after'] else '不'}可用；kill -9 后 {out['recovery_s']:.1f}s 恢复且请求{'成功' if out['recovery_ok'] else '失败'}")
    out["ok"] = (sum(v for k, v in out["malformed_codes"].items() if k >= 500 or k == -1) == 0 and out["alive_after"]
                 and out["recovery_ok"] and out["recovery_s"] <= 15)
    return out


def soak_experiment(cfg: dict, tok, log_path: str, duration_s: float) -> dict:
    sc, so, cr = cfg["server"], cfg["soak"], cfg["criteria"]
    with mlx_server(sc["model"], sc["port"], log_path=log_path) as srv:
        soak = Soak(tok, cfg["filler"], so["isl"], so["osl"])
        asyncio.run(run_group(srv.base, srv.model, soak._requests(4, 64, 8), 2, tok))        # 预热
        t0 = time.perf_counter()
        slices, quality, t_q = [], [], 0.0
        while True:
            elapsed = time.perf_counter() - t0
            if elapsed >= duration_s:
                break
            conc = so["concurrency"][int(elapsed // so["wave_s"]) % len(so["concurrency"])]
            slice_s = min(so["slice_s"], duration_s - elapsed)
            slices.append(asyncio.run(soak.slice(srv, slice_s, conc, time.perf_counter() - t0)))
            if not quality or slices[-1].t - t_q >= so["quality_s"]:
                quality.append({"t": slices[-1].t, **asyncio.run(soak.quality(srv))})
                t_q = slices[-1].t
        samples = [{"t": s.t, "rss_mb": s.rss_mb} for s in slices]
        lv = leak_verdict(samples, cr["rss_slope_mb_h_max"])
    total = sum(s.requests for s in slices)
    errors = sum(sum(s.errors.values()) for s in slices)
    ttft = [s.ttft_p50 for s in slices if s.ttft_p50 == s.ttft_p50]
    head = [s.ttft_p50 for s in slices if s.t <= 1800 and s.ttft_p50 == s.ttft_p50]
    tail = [s.ttft_p50 for s in slices if s.t >= duration_s - 1800 and s.ttft_p50 == s.ttft_p50]
    drift = (sum(tail) / len(tail)) / (sum(head) / len(head)) - 1 if head and tail else float("nan")
    q_min = min((q["match"] for q in quality if not q["baseline"]), default=float("nan"))
    verdict = {
        "duration_s": duration_s, "requests": total, "errors": errors, "error_rate": errors / total if total else float("nan"),
        "leak": lv, "quality_min": q_min, "quality_checks": quality, "ttft_drift": drift, "ttft_head_p50_s": sum(head) / len(head) if head else float("nan"),
        "ttft_tail_p50_s": sum(tail) / len(tail) if tail else float("nan"),
        "rss_first": slices[0].rss_mb, "rss_last": slices[-1].rss_mb, "fds_first": slices[0].fds, "fds_last": slices[-1].fds,
        "therm_last": slices[-1].therm,
    }
    verdict["checks"] = {"error_rate": verdict["error_rate"] < cr["error_rate_max"], "leak": not lv["leak"],
                         "quality": q_min >= cr["quality_min"] if q_min == q_min else None, "ttft_drift": abs(drift) < cr["ttft_drift_max"]}
    verdict["ok"] = all(v for v in verdict["checks"].values() if v is not None)
    return {"slices": [s.__dict__ for s in slices], "summary": verdict}


def write_card(path: Path, cfg: dict, leak: dict | None, faults: dict | None, soak: dict | None, secs: float) -> None:
    cr = cfg["criteria"]
    L = [f"# stackqa 08 · 稳定性（泄漏检出 / 故障注入 / 长稳）\n",
         f"- 机器：{platform.machine()}，macOS {platform.mac_ver()[0]}；MLX {mx.__version__}，mlx-lm {md.version('mlx-lm')}，torch {torch.__version__}；"
         f"耗时 {secs / 60:.1f} 分钟；生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}\n"]
    if leak:
        L += ["## 一、泄漏检出（mock 服务，每请求留住 1 MB）\n",
              "| 运行 | 首次采样 RSS | 末次采样 RSS | 斜率 (MB/h) | R² | 报警时刻 | 结论 |", "|:---|---:|---:|---:|---:|:---|:---:|"]
        for name, title in (("control", "不带泄漏（对照）"), ("leaky", "每请求泄漏 1 MB")):
            v = leak[name]
            L.append(f"| {title} | {v['rss_first']:.0f} MB | {v['rss_last']:.0f} MB | {v['slope_mb_per_h']:+.0f} | {v['r2']:.3f} | "
                     f"{('%.0fs' % v['alarm_s']) if v['alarm_s'] is not None else '未报警'} | {'✅ 检出' if name == 'leaky' and leak['detected'] else ('✅ 误报 0' if name == 'control' and not v['leak'] else '❌')} |")
        L += ["", f"判据：斜率 > {cr['rss_slope_mb_h_max']} MB/h 且 R² ≥ 0.8 双条件；要求 30 分钟内报警。\n"]
    if faults:
        fc = cfg["faults"]
        L += ["## 二、故障注入\n",
              "| 注入 | 规模 | 结果 | 判据 |", "|:---|:---|:---|:---|",
              f"| 畸形请求 | {fc['malformed']} 条（空体 / 坏 JSON / 缺字段 / 负 max_tokens / 超长消息…） | 状态码分布 {faults['malformed_codes']} | 无 5xx、无断连 {'✅' if sum(v for k, v in faults['malformed_codes'].items() if k >= 500 or k == -1) == 0 else '❌'} |",
              f"| 超长输入 | ISL {faults['long_context']['isl']} token | HTTP {faults['long_context']['status']} | 明确应答，不挂死 |",
              f"| 流式中途断开 | {faults['aborted_streams']} 次 | 之后服务{'仍' if faults['alive_after'] else '不'}可用，句柄数 {faults['fds_after']} | 服务存活 {'✅' if faults['alive_after'] else '❌'} |",
              f"| kill -9 | 服务进程被杀后由守护脚本拉起 | {faults['recovery_s']:.1f}s 后请求{'成功' if faults['recovery_ok'] else '失败'} | ≤ 15s {'✅' if faults['recovery_ok'] and faults['recovery_s'] <= 15 else '❌'} |"]
    if soak:
        v = soak["summary"]
        L += ["\n## 三、长稳\n",
              f"时长 {v['duration_s'] / 60:.0f} 分钟，{v['requests']} 个请求，并发波形 {cfg['soak']['concurrency']}（每 {cfg['soak']['wave_s'] / 60:.0f} 分钟切换），"
              f"时间片 {cfg['soak']['slice_s']}s，质量检测每 {cfg['soak']['quality_s'] / 60:.0f} 分钟一次。\n",
              "| 判据 | 实测 | 要求 | 结论 |", "|:---|:---|:---|:---:|",
              f"| 错误率 | {v['error_rate']:.4%}（{v['errors']}/{v['requests']}） | < {cr['error_rate_max']:.1%} | {'✅' if v['checks']['error_rate'] else '❌'} |",
              f"| RSS 斜率 | {v['leak']['slope_mb_per_h']:+.1f} MB/h，R² {v['leak']['r2']:.3f}（{v['rss_first']:.0f} → {v['rss_last']:.0f} MB） | < {cr['rss_slope_mb_h_max']} MB/h | {'✅' if v['checks']['leak'] else '❌'} |",
              f"| 输出质量一致率 | 最低 {v['quality_min']:.0%}（{len([q for q in v['quality_checks'] if not q['baseline']])} 次检测） | ≥ {cr['quality_min']:.0%} | {'✅' if v['checks']['quality'] else ('—' if v['checks']['quality'] is None else '❌')} |",
              f"| TTFT 首尾漂移 | 首 30 分钟 p50 {v['ttft_head_p50_s'] * 1e3:.0f}ms → 末 30 分钟 {v['ttft_tail_p50_s'] * 1e3:.0f}ms（{v['ttft_drift']:+.1%}） | < {cr['ttft_drift_max']:.0%} | {'✅' if v['checks']['ttft_drift'] else '❌'} |",
              "", f"句柄数 {v['fds_first']} → {v['fds_last']}；复测后热状态：{v['therm_last'] or '无热限制记录'}", "",
              "## 四、时间序列（每 10 分钟一行）\n", "| 时刻 (min) | 并发 | RSS (MB) | 句柄 | TTFT p50 (ms) | TPOT p50 (ms) | 错误 |", "|---:|---:|---:|---:|---:|---:|---:|"]
    if soak:
        step = max(1, len(soak["slices"]) // 14)
        for s in soak["slices"][::step] + [soak["slices"][-1]]:
            L.append(f"| {s['t'] / 60:.0f} | {s['concurrency']} | {s['rss_mb']:.0f} | {s['fds']} | {s['ttft_p50'] * 1e3:.0f} | {s['tpot_p50'] * 1e3:.1f} | {sum(s['errors'].values())} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--tmp", default="tmp")
    ap.add_argument("--only", choices=("leak", "faults", "soak", "all"), default="all")
    ap.add_argument("--duration", type=float, help="覆盖配置里的长稳时长（秒）——缩时冒烟用")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    base_dir = Path(args.config).resolve().parent.parent
    t0, leak, faults, soak = time.perf_counter(), None, None, None
    if args.only in ("leak", "all"):
        print("=====> [leak] 泄漏检出：mock 服务每请求留住 1 MB", flush=True)
        leak = leak_experiment(cfg)
    tok = AutoTokenizer.from_pretrained(str(Path(cfg["server"]["tokenizer"]).expanduser()))
    if args.only in ("faults", "all"):
        print("=====> [faults] 故障注入：畸形请求 / 超长输入 / 流式中途断开 / kill -9", flush=True)
        faults = fault_injection(cfg, tok, str(tmp / "mlx_server.log"))
    if args.only in ("soak", "all"):
        dur = args.duration or cfg["soak"]["duration_s"]
        print(f"=====> [soak] 长稳 {dur / 60:.0f} 分钟", flush=True)
        soak = soak_experiment(cfg, tok, str(tmp / "mlx_soak.log"), dur)
        v = soak["summary"]
        print(f"  {v['requests']} 请求，错误率 {v['error_rate']:.4%}；RSS 斜率 {v['leak']['slope_mb_per_h']:+.1f} MB/h（R² {v['leak']['r2']:.3f}）；"
              f"质量一致率最低 {v['quality_min']:.0%}；TTFT 首尾漂移 {v['ttft_drift']:+.1%}", flush=True)
    # 与既有 tmp/soak.json 合并（必须在渲染卡片之前）：分段跑（leak / faults / soak 分三次）也能汇出完整数据卡
    prev_path = tmp / "soak.json"
    if prev_path.exists():
        try:
            prev = json.loads(prev_path.read_text(encoding="utf-8"))
            leak = leak if leak is not None else prev.get("leak")
            faults = faults if faults is not None else prev.get("faults")
            soak = soak if soak is not None else prev.get("soak")
        except (json.JSONDecodeError, AttributeError):
            pass
    card = (base_dir / cfg["outputs"]["card"]).resolve()
    write_card(card, cfg, leak, faults, soak, time.perf_counter() - t0)
    (tmp / "soak.json").write_text(json.dumps({"leak": leak, "faults": faults, "soak": soak}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    ok = all(x is None or x.get("ok", x.get("detected")) for x in (leak, faults, soak))
    print(f"\n{'通过' if ok else '未全部通过'}，耗时 {(time.perf_counter() - t0) / 60:.1f} 分钟 → {card}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

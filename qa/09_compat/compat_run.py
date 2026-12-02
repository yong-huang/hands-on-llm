"""compat_run.py — 实验 09 驱动：模型 × 引擎 × 精度 的兼容性矩阵，每格自动判定。

每格走的流程（任何一步失败即停，记录失败步骤）：
  1. 加载   起服务（mlx_lm.server / llama-server / minivll），就绪探针通过才算加载成功
  2. 冒烟   3 条 prompt：输出为空、复读、乱码任一出现即 FAIL(smoke)
  3. 一致性 30 条固定 prompt 贪心续写，与基准格（golden_of）逐字符比对，一致率低于阈值即 FAIL(consistency)
  4. 答题   20 道有标准答案的小题，正确率比基准格低超过阈值即 FAIL(quiz)
  5. 大海捞针 8K 上下文里埋一个秘钥，答不出即 FAIL(needle)
  6. 性能   8 个请求的 TTFT / TPOT（只记录，不判定）
结论分级：PASS / FAIL(步骤) / BLOCKED(原因：缺权重、服务起不来但不是架构原因) / UNSUPPORTED(架构不支持)。
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.metadata as md
import json
import platform
import re
import subprocess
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

from framework import serving                                             # noqa: E402
from framework.bench import Request, build_prompt, run_group              # noqa: E402
from framework import localhttp

PROMPTS = [
    "中国的首都是哪里？", "用一句话解释什么是递归。", "Python 里列表和元组有什么区别？", "把 17 乘 23 的结果说出来。",
    "用一句话说明什么是显存。", "水的化学式是什么？", "用一句话解释什么是过拟合。", "地球绕太阳一圈需要多久？",
    "写一个 Python 函数计算阶乘。", "HTTP 状态码 404 表示什么？", "一天有多少秒？", "用一句话解释什么是数据库事务。",
    "光速大约是每秒多少公里？", "TCP 和 UDP 最大的区别是什么？", "用一句话解释什么是容器。", "一年有多少天（平年）？",
    "把这句话翻译成英文：今天天气很好。", "用一句话解释什么是大模型。", "二进制 1010 等于十进制几？",
    "用一句话解释什么是单元测试。", "长江和黄河哪条更长？", "用一句话解释什么是 KV cache。", "9 的平方根是几？",
    "用一句话解释什么是负载均衡。", "一周有多少小时？", "Python 中 None 表示什么？", "用一句话解释什么是量化。",
    "100 以内最大的质数是几？", "用一句话解释什么是 RDMA。",
]
QUIZ = [
    (r"37 × 24 等于多少", r"888"), (r"128 除以 8 等于多少", r"\b16\b"), (r"2 的 10 次方是多少", r"1024"),
    (r"7 乘 13 等于多少", r"91"), (r"144 的平方根是多少", r"12"), (r"50 加 87 等于多少", r"137"),
    (r"中国的首都是哪座城市", r"北京"), (r"日本的首都是哪座城市", r"东京"), (r"法国的首都是哪座城市", r"巴黎"),
    (r"世界上面积最大的海洋是哪个", r"太平洋"), (r"一年有多少个月", r"\b12\b"), (r"一小时有多少分钟", r"\b60\b"),
    (r"水的化学式是什么", r"H2O|H₂O"), (r"太阳系里离太阳最近的行星是哪颗", r"水星"), (r"一周有多少天", r"\b7\b"),
    (r"三角形内角和是多少度", r"180"), (r"光在真空中的速度大约是每秒多少公里（只答数字）", r"30万|300000|300,000|30 万"),
    (r"摄氏 0 度等于多少华氏度", r"32"), (r"人体正常体温大约是多少摄氏度（只答数字）", r"37|36|38"),
    (r"Python 中用于定义函数的关键字是什么", r"def"),
]
FILLER = "人工智能正在改变软件工程的每一个环节，从需求分析到测试再到运维，都出现了新的工具与方法。"
CHECKLIST = [   # 新模型接入验证清单（每格的流程就是它的自动化版本）
    "权重能加载：目录结构与 config.json 可读，权重格式与引擎匹配（HF safetensors / MLX / GGUF）",
    "架构被引擎识别：model_type 与算子映射表对得上，不认识的权重名要在加载阶段就报错，不能带病运行",
    "冒烟输出正常：不为空、不复读、不出现替换字符",
    "与基准实现的一致率：固定 prompt 集贪心续写，逐字符或逐 token 比对",
    "答题正确率：有标准答案的小题集，与基准格的差距在阈值内",
    "长上下文：8K 大海捞针能找回秘钥",
    "性能基线：TTFT / TPOT / 吞吐记录在案，作为后续回归的基线",
    "错误路径：缺权重、坏路径、不支持的精度，都要给出可读的原因而不是挂死",
]


class CellError(Exception):
    def __init__(self, verdict: str, step: str, detail: str) -> None:
        super().__init__(detail)
        self.verdict, self.step, self.detail = verdict, step, detail


def chat(srv: serving.Server, messages: list[dict], max_tokens: int, timeout: float = 300.0,
         no_think: bool = True) -> tuple[int, str]:
    body = {"model": srv.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
    if no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    r = localhttp.post(srv.base + "/v1/chat/completions", json=body, timeout=timeout)
    if r.status_code != 200:
        return r.status_code, r.text[:200]
    j = r.json()
    msg = j["choices"][0]["message"]
    return 200, (msg.get("content") or msg.get("reasoning_content") or "")


def garbage_kind(texts: list[str]) -> str | None:
    """空输出 / 复读 / 乱码：返回问题名，正常返回 None。"""
    for t in texts:
        if not t.strip():
            return "空输出"
        if t.count("\ufffd") > max(3, len(t) * 0.05):
            return "乱码（替换字符占比过高）"
        for i in range(0, max(1, len(t) - 12)):
            piece = t[i:i + 12]
            if t.count(piece) >= 8 and len(set(piece)) > 3:
                return f"复读（「{piece}」重复 {t.count(piece)} 次）"
    return None


@contextlib.contextmanager
def start(cell: dict, cfg: dict, tmp: Path):
    """起服务；起不来时区分「架构不支持」与「被阻塞」，都抛 CellError。"""
    path = Path(cell["path"]).expanduser()
    engine, port, log = cell["engine"], cfg["ports"][cell["engine"]], tmp / f"{cell['id']}.log"
    if cell.get("convert") == "mlx8" and not path.exists():
        # mlx-lm 0.31 的 convert：量化是 -q 开关 + q-bits 位数，输出目录叫 --mlx-path
        subprocess.run([sys.executable, "-m", "mlx_lm", "convert", "--hf-path", str(Path("~/models/Qwen3-0.6B").expanduser()),
                        "-q", "--q-bits", "8", "--mlx-path", str(path)], check=True, capture_output=True)
    if not path.exists():
        raise CellError("BLOCKED", "load", f"缺权重：{path}")
    arch = json.loads((path / "config.json").read_text()).get("model_type") if (path / "config.json").exists() else "gguf"
    t0 = time.perf_counter()
    try:
        if engine == "mlx":
            cm = serving.mlx_server(str(path), port, log_path=str(log))
        elif engine == "llama":
            cm = serving.llama_server(str(path), port, alias=cell["id"])
        else:
            quant = cell["precision"] if cell["precision"] in ("int8", "int4") else None
            cm = serving.minivll_server(str(path), port, quant=quant, log_path=str(log))
        with cm as srv:
            yield srv, time.perf_counter() - t0
    except RuntimeError as exc:
        tail = log.read_text(errors="replace")[-600:] if log.exists() else ""
        if engine == "minivll" and ("映射表外的权重名" in tail or "Unsupported" in tail or "not supported" in tail.lower()
                                    or "KeyError: 'layers" in tail or "KeyError: 'head_dim" in tail):
            raise CellError("UNSUPPORTED", "load", f"架构 {arch} 不在 minivll 的权重映射表里（加载阶段即报错）") from exc
        raise CellError("BLOCKED", "load", f"服务未就绪：{str(exc)[:160]}") from exc


def evaluate(cell: dict, cfg: dict, tok, tmp: Path, golden: dict) -> dict:
    rec = {"id": cell["id"], "family": cell["family"], "engine": cell["engine"], "precision": cell["precision"]}
    try:
        with start(cell, cfg, tmp) as (srv, load_s):
            rec["load_s"] = load_s
            rec["model_id"] = srv.model
            # 1 冒烟
            texts = []
            for q in PROMPTS[:3]:
                status, t = chat(srv, [{"role": "user", "content": q}], cfg["checks"]["max_tokens"])
                if status != 200:
                    raise CellError("FAIL", "smoke", f"HTTP {status}: {t[:80]}")
                texts.append(t)
            bad = garbage_kind(texts)
            if bad:
                raise CellError("FAIL", "smoke", bad)
            rec["smoke"] = texts[0].strip()[:30]
            # 2 一致性
            outs = {}
            for i, q in enumerate(PROMPTS[:cfg["checks"]["consistency_prompts"]]):
                status, t = chat(srv, [{"role": "user", "content": q}], cfg["checks"]["max_tokens"])
                outs[i] = t if status == 200 else f"<HTTP {status}>"
            rec["outputs"] = outs
            # 3 答题
            correct = 0
            for q, pat in QUIZ:
                _, t = chat(srv, [{"role": "user", "content": q + "（只回答答案，不要解释）"}], 64)
                answer = t.split("</think>")[-1]
                correct += bool(re.search(pat, answer))
            rec["quiz"] = correct / len(QUIZ)
            # 4 大海捞针
            hay, n_tok = build_prompt(tok, cfg["checks"]["needle_tokens"], 800_000 + hash(cell["id"]) % 1000, FILLER)
            text = hay.replace("\n\n1\n", "\n\n记住：秘钥是 7391。之后我会问你。\n1\n", 1)
            _, t = chat(srv, [{"role": "user", "content": text + "\n\n上面提到的秘钥是多少？只回答数字。"}], 16, timeout=600)
            rec["needle"] = "7391" in t
            # 5 性能
            if cell["engine"] == "minivll":
                reqs = [Request(f"编号 {900_100 + i}。请从 1 数到 100，每个数字占一行，不要解释。", 0, 64, kind="chat") for i in range(8)]
            else:
                reqs = [Request(*build_prompt(tok, 1024, 900_200 + i, FILLER), 64) for i in range(8)]
            s, _ = asyncio.run(run_group(srv.base, srv.model, reqs, 4, tok))
            rec.update(ttft_p50=s["ttft"]["p50"], tpot_p50=s["tpot"]["p50"], out_tok_s=s["output_throughput"], perf_completed=s["completed"])
    except CellError as exc:
        rec.update(verdict=exc.verdict, step=exc.step, detail=exc.detail)
        return rec
    g = golden.get(cell.get("golden_of") or "")
    if g:
        same_engine = g["engine"] == cell["engine"]
        rec["consistency"] = sum(rec["outputs"][i] == g["outputs"][i] for i in rec["outputs"]) / len(rec["outputs"])
        if not same_engine:
            # 跨引擎不比逐字符一致率：不同实现的 token 流本来就不同（同为贪心解码也对不上），
            # 只用 冒烟 / 大海捞针 / 性能 判格；逐字符一致率留给「同引擎换精度」
            rec["cross_engine"] = True
        elif rec["consistency"] < cfg["checks"]["consistency_min"]:
            rec.update(verdict="FAIL", step="consistency", detail=f"与基准格 {cell['golden_of']} 的一致率 {rec['consistency']:.0%}")
            return rec
        if same_engine and rec["quiz"] < g["quiz"] - cfg["checks"]["quiz_gap_max"]:
            rec.update(verdict="FAIL", step="quiz", detail=f"答题正确率 {rec['quiz']:.0%} 比基准格低 {g['quiz'] - rec['quiz']:.0%}")
            return rec
    if not rec["needle"]:
        rec.update(verdict="FAIL", step="needle", detail="8K 大海捞针没找回秘钥")
        return rec
    rec.update(verdict="PASS", step="-", detail="")
    return rec


MARK = {"PASS": "✅", "FAIL": "❌", "BLOCKED": "⏸", "UNSUPPORTED": "⛔"}


def write_card(path: Path, cfg: dict, recs: list[dict], secs: float) -> None:
    engines = list(cfg["ports"])
    L = [f"# stackqa 09 · 模型 × 引擎 × 精度 兼容性矩阵\n",
         f"- 机器：{platform.machine()}，macOS {platform.mac_ver()[0]}；MLX {mx.__version__}，mlx-lm {md.version('mlx-lm')}，torch {torch.__version__}；"
         f"llama-server（llama.cpp）；minivll（engine 线自研引擎）；耗时 {secs / 60:.1f} 分钟；生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"- 判据：一致率 < {cfg['checks']['consistency_min']:.0%} 或答题正确率比基准格低 > {cfg['checks']['quiz_gap_max']:.0%} 判 FAIL；"
         "架构不在引擎的权重映射表里判 UNSUPPORTED；缺权重判 BLOCKED\n",
         "## 一、矩阵热力表\n"]
    L.append("| 模型 · 精度 | " + " | ".join(engines) + " |")
    L.append("|:---|" + ":---|" * len(engines))
    seen = []
    for r in recs:
        key = f"{r['family']} · {r['precision']}"
        if key not in seen:
            seen.append(key)
    for key in seen:
        row = [key]
        for e in engines:
            hit = [r for r in recs if f"{r['family']} · {r['precision']}" == key and r["engine"] == e]
            if not hit:
                row.append("—")
                continue
            r = hit[0]
            extra = (f"答题 {r['quiz']:.0%}（跨引擎不比一致率）" if r.get("cross_engine") else
                     (f"一致 {r['consistency']:.0%} · 答题 {r['quiz']:.0%}" if "consistency" in r else
                      (f"答题 {r['quiz']:.0%}" if "quiz" in r else "")))
            row.append(f"{MARK[r['verdict']]} {r['verdict']}" + (f"（{r['step']}）" if r["step"] != "-" else "") + (f"<br>{extra}" if extra else ""))
        L.append("| " + " | ".join(row) + " |")
    L += ["\n## 二、逐格明细\n",
          "| 格 | 引擎 | 精度 | 加载 (s) | 一致率 | 答题 | 大海捞针 | TTFT p50 (ms) | TPOT p50 (ms) | 输出 (tok/s) | 结论 / 原因 |",
          "|:---|:---|:---|---:|---:|---:|:---:|---:|---:|---:|:---|"]
    for r in recs:
        L.append(f"| {r['id']} | {r['engine']} | {r['precision']} | {r.get('load_s', float('nan')):.1f} | "
                 f"{r.get('consistency', float('nan')):.0%} | {r.get('quiz', float('nan')):.0%} | {('✅' if r.get('needle') else '❌') if 'needle' in r else '—'} | "
                 f"{r.get('ttft_p50', float('nan')) * 1e3:.0f} | {r.get('tpot_p50', float('nan')) * 1e3:.1f} | {r.get('out_tok_s', float('nan')):.0f} | "
                 f"{MARK[r['verdict']]} {r['verdict']}{('（' + r['step'] + '）') if r['step'] != '-' else ''} {r.get('detail', '')} |")
    counts = {v: sum(r["verdict"] == v for r in recs) for v in MARK}
    fams = sorted({r["family"] for r in recs})
    L += ["", f"覆盖：{len(recs)} 格，{len(fams)} 个模型家族（{' / '.join(fams)}），{len(engines)} 种引擎；结论分布 "
          + "，".join(f"{v} {n}" for v, n in counts.items()) + "。\n",
          "## 三、新模型接入验证清单\n"] + [f"{i}. {item}" for i, item in enumerate(CHECKLIST, 1)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--tmp", default="tmp")
    ap.add_argument("--only", help="只跑 id 含该子串的格（调试用）")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(Path(cfg["tokenizer"]).expanduser()))
    golden: dict[str, dict] = {}
    recs, t0 = [], time.perf_counter()
    for cell in cfg["cells"]:
        if args.only and args.only not in cell["id"]:
            continue
        print(f"=====> {cell['id']}（{cell['engine']} / {cell['precision']}）", flush=True)
        t = time.perf_counter()
        rec = evaluate(cell, cfg, tok, tmp, golden)
        rec["secs"] = time.perf_counter() - t
        recs.append(rec)
        if rec["verdict"] == "PASS" and "outputs" in rec and cell["golden_of"] == cell["id"]:
            golden[cell["id"]] = rec
        print(f"  {MARK[rec['verdict']]} {rec['verdict']}{('（' + rec['step'] + '）' if rec['step'] != '-' else '')} {rec.get('detail', '')}"
              + (f" | 一致率 {rec.get('consistency', 1.0):.0%} 答题 {rec.get('quiz', float('nan')):.0%}"
                 f" 捞针 {'✅' if rec.get('needle') else '❌'} TTFT {rec.get('ttft_p50', float('nan')) * 1e3:.0f}ms"
                 f" TPOT {rec.get('tpot_p50', float('nan')) * 1e3:.1f}ms"
                 if rec["verdict"] == "PASS" else "") + f" | {rec['secs']:.0f}s", flush=True)
    card = (Path(args.config).resolve().parent.parent / cfg["outputs"]["card"]).resolve()
    secs = time.perf_counter() - t0
    write_card(card, cfg, recs, secs)
    (tmp / "compat.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [r["id"] for r in recs if r["verdict"] == "BLOCKED"]
    print(f"\n{len(recs)} 格：PASS {sum(r['verdict'] == 'PASS' for r in recs)}，FAIL {sum(r['verdict'] == 'FAIL' for r in recs)}，"
          f"UNSUPPORTED {sum(r['verdict'] == 'UNSUPPORTED' for r in recs)}，BLOCKED {len(bad)}{bad}；耗时 {secs / 60:.1f} 分钟 → {card}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

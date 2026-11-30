"""locate.py — 精度异常定位演练：植入 5 个缺陷，逐个走完「现象 → 首发散层 → 子模块 → 根因确认 → 修复 → 回归」。

定位流程（每个缺陷）：
  1. 模型级现象：logits 最大偏差、argmax 一致率、贪心续写是否一致——这是上层能看到的全部；
  2. 逐层对拍：被测实现（minivll）与参考实现（HF transformers）每个子模块的输出两两比对；
  3. 二分找首发散层（发散一旦发生会向后传播，所以可以二分；脚本用线性扫描核对二分结果）；
  4. 层内按执行顺序找首发散的子模块（input_norm → attn → post_norm → mlp）；
  5. 根因确认：按子模块类型跑确认探针（频率表 / 因果性 / 生效的 eps / 低精度往返 / 权重审计）；
  6. 撤掉缺陷后回归：全链路必须回到基线。

缺陷全部通过 monkeypatch 或源码级变异注入，不改 engine/minivll 的文件。
"""
from __future__ import annotations

import argparse
import inspect
import json
import platform
import sys
import textwrap
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "engine")]   # qa/（framework）与 engine/（minivll）

from minivll import model as M                                           # noqa: E402
from minivll import quantize as Q                                        # noqa: E402
from minivll.attention import Attention                                  # noqa: E402
from minivll.layers import RMSNorm                                       # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer             # noqa: E402

from framework.layer_probe import GoldenTracer, LowPrecision, Tracer, compare_traces, locate   # noqa: E402


# ---- 缺陷注入 -------------------------------------------------------------------
def mutate_method(cls, old: str, new: str):
    """源码级变异：把 cls.forward 源码里的 old 换成 new 后重新定义，不改动原文件。返回还原函数。"""
    src = textwrap.dedent(inspect.getsource(cls.forward))
    assert old in src, f"变异点不在源码里：{old!r}"
    ns: dict = {}
    exec(src.replace(old, new, 1), cls.forward.__globals__, ns)
    saved = (cls.forward, cls.__call__)
    cls.forward = cls.__call__ = ns["forward"]

    def restore() -> None:
        cls.forward, cls.__call__ = saved
    return restore


def apply_rope_theta(model, p: dict):
    inv = model.rope.inv_freq
    model.rope.inv_freq = 1.0 / (float(p["theta"]) ** (torch.arange(0, model.rope.head_dim, 2).float() / model.rope.head_dim))
    return lambda: setattr(model.rope, "inv_freq", inv)


def apply_mask_shift(model, p: dict):
    return mutate_method(Attention, "keys <= idx,", f"keys <= idx + {p['shift']},")


def apply_rms_eps(model, p: dict):
    return mutate_method(RMSNorm, "+ self.eps", f"+ {float(p['eps']):g}")


def apply_layer_lowprec(model, p: dict):
    layer = model.layers[p["layer"]]
    orig = layer.attn
    layer.attn = LowPrecision(orig, getattr(torch, p["dtype"]))
    return lambda: setattr(layer, "attn", orig)


def apply_quant_scale(model, p: dict):
    mlp = model.layers[p["layer"]].mlp
    w0 = mlp.down_w
    q, s = Q.quantize_int8(w0)
    mlp.down_w = Q.dequant_int8(q, s * float(p["factor"]))
    return lambda: setattr(mlp, "down_w", w0)


BUGS = {   # name → (一句话描述, 注入函数, 根因确认要跑的探针)
    "rope_theta": ("RoPE 的 base 配错：用了 1e4，配置里是 1e6", apply_rope_theta, ("rope", "dtype")),
    "mask_shift": ("causal mask 多放开一个位置（能看到下一个 token）", apply_mask_shift, ("causality", "dtype")),
    "rms_eps": ("RMSNorm 里的 eps 硬编码成 1e-2（配置是 1e-6）", apply_rms_eps, ("eps", "dtype")),
    "layer_lowprec": ("单层的注意力权重与激活以 bf16 计算", apply_layer_lowprec, ("dtype", "causality")),
    "quant_scale": ("int8 反量化的 scale 偏大 5%", apply_quant_scale, ("weights", "dtype")),
}


# ---- 根因确认探针 -----------------------------------------------------------------
def probe_rope(sut, hf) -> str:
    a, b = sut.rope.inv_freq.double(), hf.model.rotary_emb.inv_freq.double()
    rel = float((a - b).abs().max() / b.abs().max())
    if rel < 1e-6:
        return "RoPE 频率表与参考一致"
    theta = lambda inv: float(inv[10] ** -(inv.numel() * 2 / 20))      # inv_freq[i] = θ^(-2i/d) → θ = inv[i]^(-d/2i)，取 i=10
    return f"RoPE 频率表与参考不一致（max|Δ| 相对 {rel:.1e}）：被测 base ≈ {theta(a):.3g}，参考 base ≈ {theta(b):.3g}"


def probe_causality(sut, layer: int, ids: list[int]) -> str:
    """改动位置 j 的 token，看位置 0 的层输出变不变。正常应当不变（只能看到 ≤ 自己的位置）。"""
    tracer = Tracer(sut)
    base = tracer.run(ids)[1][f"L{layer}"][0]
    for j in range(1, min(4, len(ids))):
        ids2 = list(ids)
        ids2[j] = (ids2[j] + 1) % 151936
        leak = float((base - tracer.run(ids2)[1][f"L{layer}"][0]).abs().max())
        if leak > 0:
            return f"因果性被破坏：只改动位置 {j} 的 token，位置 0 的输出就变了（max|Δ| {leak:.2e}）"
    return "位置 0 的输出不受后续 token 影响（因果掩码正常）"


def probe_eps(sut, layer: int, tracer: Tracer) -> str:
    norm, x = sut.layers[layer].input_norm, tracer.inputs[f"L{layer}.input_norm"]
    y = sut.layers[layer].input_norm(x)
    best = min(((float((_rms(x, norm.weight, e) - y).abs().max()), e) for e in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)),
               key=lambda t: t[0])
    cfg_eps = sut.cfg.get("rms_norm_eps", 1e-6)
    if best[1] == cfg_eps:
        return f"RMSNorm 实际生效的 eps ≈ {best[1]:g}，与配置一致"
    return f"RMSNorm 实际生效的 eps ≈ {best[1]:g}，而配置是 {cfg_eps:g}（模块属性里写的也是 {norm.eps:g}）"


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.to(torch.float32)
    return x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * w.to(torch.float32)


def probe_dtype(sut, layer: int, sub: str, tracer: Tracer) -> str:
    """输出若能被 bf16 / fp16 无损往返，说明这个子模块是在低精度下算的。"""
    y = tracer.trace[f"L{layer}.{sub}"]
    for dt in (torch.bfloat16, torch.float16):
        if torch.equal(y, y.to(dt).float()):
            return f"该子模块的输出可被 {str(dt).removeprefix('torch.')} 无损表示（{y.numel()} 个元素逐位往返一致）→ 权重与激活在低精度下计算"
    return "输出不是 bf16 / fp16 可表示的集合（按 fp32 计算）"


def probe_weights(sut, hf, layer: int) -> str:
    """权重审计：被测权重是不是「int8(参考权重) 以某个倍数的 scale 反量化」。"""
    ws = sut.layers[layer].mlp.down_w.detach().float()
    wr = hf.model.layers[layer].mlp.down_proj.weight.detach().float()
    direct = float((ws - wr).abs().max())
    q, s = Q.quantize_int8(wr)
    exact = q.float() * s.float()
    err_exact = float((ws - exact).abs().max())
    mask = exact.abs() > 1e-6
    factor = float((ws / exact)[mask].median())
    err_f = float((ws - factor * exact).abs().max())
    if direct < 1e-6:
        return "权重与参考逐位一致"
    return (f"权重 ≠ 参考权重（max|Δ| {direct:.1e}）；按精确 scale 做 int8 反量化 max|Δ| {err_exact:.1e}，"
            f"按 {factor:.3g}× scale 反量化 max|Δ| {err_f:.1e} → scale 被放大了 {factor:.3g} 倍")


def confirm(sut, hf, layer, sub, ids, probes, tracer: Tracer) -> list[str]:
    out = []
    for p in probes:
        if p == "rope":
            out.append(probe_rope(sut, hf))
        elif p == "causality":
            out.append(probe_causality(sut, layer, ids))
        elif p == "eps":
            out.append(probe_eps(sut, layer, tracer))
        elif p == "dtype":
            out.append(probe_dtype(sut, layer, sub, tracer))
        elif p == "weights":
            out.append(probe_weights(sut, hf, layer))
    return out


# ---- 模型级现象与贪心续写 -----------------------------------------------------------
@torch.no_grad()
def sut_greedy(model, ids: list[int], n: int) -> list[int]:
    cache = M.KVCache(len(model.layers))
    logits, cache = model.forward(ids, cache)
    out = []
    for _ in range(n):
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        logits, cache = model.forward([nxt], cache)
    return out


@torch.no_grad()
def symptom(sut, hf, tok, prompts: list[str], gcfg: dict) -> dict:
    logits_max, agree, greedy_ok, pairs = 0.0, [], 0, []
    for i, text in enumerate(prompts):
        ids = tok(text, return_tensors="pt").input_ids[0].tolist()
        ref = hf(input_ids=torch.tensor(ids)[None]).logits[0]
        got, _ = sut.forward(ids, None)
        logits_max = max(logits_max, float((got[0] - ref).abs().max()))
        agree.append(float((got[0].argmax(-1) == ref.argmax(-1)).float().mean()))
        if i < gcfg["prompts"]:
            a = sut_greedy(sut, ids, gcfg["max_new_tokens"])
            b = hf.generate(input_ids=torch.tensor(ids)[None], max_new_tokens=gcfg["max_new_tokens"], do_sample=False)[0][len(ids):].tolist()
            greedy_ok += a == b
            if a != b and len(pairs) < 1:
                pairs.append((tok.decode(a), tok.decode(b)))
    return dict(logits_max=logits_max, argmax_agree=sum(agree) / len(agree), greedy_ok=greedy_ok,
                greedy_n=min(gcfg["prompts"], len(prompts)), first_diff=pairs[0] if pairs else None)


# ---- 主流程 ------------------------------------------------------------------------
def diagnose(model, gold: list[dict], ids_list: list[list[int]], thr: float) -> dict:
    """每条 prompt 逐层对拍并定位，取最早的首发散点。"""
    tracer = Tracer(model)
    per_prompt = []
    for ids, g in zip(ids_list, gold):
        _, tr = tracer.run(ids)
        per_prompt.append((compare_traces(tr, g), locate(compare_traces(tr, g), thr), tr, g))
    order = [k for k in per_prompt[0][2].keys()]
    rank = lambda loc: (loc["layer"] if loc["layer"] is not None else 10**6, order.index(loc["key"]) if loc["key"] else 10**6)   # noqa: E731
    best = min(range(len(per_prompt)), key=lambda i: rank(per_prompt[i][1]))
    diffs, loc, tr, g = per_prompt[best]
    inside = {d.key.split(".", 1)[1]: d.rel_l2 for d in diffs if d.layer == loc["layer"] and "." in d.key}
    if loc["layer"] is not None:
        inside["output"] = next(d.rel_l2 for d in diffs if d.key == f"L{loc['layer']}")
    return dict(loc=loc, diffs=diffs, inside=inside, tracer=tracer)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--tmp", default="tmp")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    base = Path(args.config).resolve().parent.parent
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    thr, base_max = float(cfg["thresholds"]["diverge_rel_l2"]), float(cfg["thresholds"]["baseline_rel_l2_max"])   # YAML 可能把 1.0e-5 读成字符串，统一转 float
    model_dir = str(Path(cfg["model"]).expanduser())
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_dir)
    hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32,
                                              attn_implementation=cfg["golden"]["attn_implementation"]).eval()
    golden = GoldenTracer(hf)
    ids_list = [tok(t, return_tensors="pt").input_ids[0].tolist() for t in cfg["prompts"]]
    gold = [golden.run(ids)[1] for ids in ids_list]
    print(f"=====> [baseline] 参考实现就绪：{len(ids_list)} 条 prompt，token 数 {[len(i) for i in ids_list]}，加载 {time.perf_counter() - t0:.1f}s")

    def load():
        return M.load_model(model_dir, dtype=getattr(torch, cfg["sut"]["dtype"]), device=cfg["sut"]["device"])[0]

    sut = load()
    runs = []
    for _ in range(cfg["repeat"]):                         # 复现性：同输入重复跑，最大相对误差逐位一致
        tracer = Tracer(sut)
        runs.append([max(d.rel_l2 for d in compare_traces(tracer.run(ids)[1], g)) for ids, g in zip(ids_list, gold)])
    baseline_max = max(max(r) for r in runs)
    deterministic = all(r == runs[0] for r in runs)
    print(f"  基线：全链路最大相对误差 {baseline_max:.2e}（判据 < {base_max:.0e}）；重复 {cfg['repeat']} 次数值{'逐位一致' if deterministic else '不一致'}")
    clean = baseline_max < base_max and deterministic

    results = []
    for name, (desc, apply, probes) in BUGS.items():
        p = cfg["bugs"][name]
        print(f"=====> [bug] {name}：{desc}")
        model = load()
        restore = apply(model, p)
        sym = symptom(model, hf, tok, cfg["prompts"], cfg["greedy"])
        diag = diagnose(model, gold, ids_list, thr)
        loc = diag["loc"]
        exp_layer, exp_sub = p["expected"]
        hit = (loc["layer"], loc["submodule"]) == (exp_layer, exp_sub)
        causes = confirm(model, hf, loc["layer"], loc["submodule"], ids_list[0], probes, diag["tracer"]) if loc["key"] else ["没有找到发散点"]
        restore()
        after = max(d.rel_l2 for d in compare_traces(Tracer(model).run(ids_list[0])[1], gold[0]))
        reg_ok = after < base_max
        print(f"  现象：logits max|Δ| {sym['logits_max']:.2e}，argmax 一致率 {sym['argmax_agree']:.0%}，"
              f"贪心续写 {sym['greedy_ok']}/{sym['greedy_n']} 一致")
        print(f"  首发散：{loc['key']}（相对 L2 误差 {loc['rel_l2']:.2e}）；二分探测的层号 {loc['probed']} → 预期 L{exp_layer}.{exp_sub} "
              f"{'✅' if hit else '❌'}")
        for c in causes:
            print(f"  根因确认：{c}")
        print(f"  修复后回归：全链路最大相对误差 {after:.2e} {'✅' if reg_ok else '❌'}")
        results.append(dict(name=name, desc=desc, symptom=sym, located=loc["key"], rel_l2=loc["rel_l2"],
                            probed=loc["probed"], inside=diag["inside"], expected=f"L{exp_layer}.{exp_sub}", hit=hit,
                            causes=causes, after=after, reg_ok=reg_ok))

    secs = time.perf_counter() - t0
    all_hit = all(r["hit"] and r["reg_ok"] for r in results)
    card = (base / cfg["outputs"]["card"]).resolve()
    write_card(card, cfg, results, dict(baseline_max=baseline_max, deterministic=deterministic, ids=ids_list, secs=secs))
    (tmp / "locate.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n定位 {sum(r['hit'] for r in results)}/{len(results)} 命中，修复后回归 {sum(r['reg_ok'] for r in results)}/{len(results)}，"
          f"基线{'干净' if clean else '不干净'}，耗时 {secs:.0f}s → {card}")
    return 0 if clean and all_hit else 1


def write_card(path: Path, cfg: dict, results: list[dict], meta: dict) -> None:
    L = [f"# stackqa 04 · 精度异常定位（逐层对拍 + 二分 + 根因确认）\n",
         f"- 机器：{platform.machine()}，macOS {platform.mac_ver()[0]}；torch {torch.__version__}；被测 minivll（CPU fp32）vs HF transformers eager（CPU fp32）",
         f"- 输入：{len(meta['ids'])} 条裸文本 prompt，token 数 {[len(i) for i in meta['ids']]}；发散阈值 相对 L2 误差 > {cfg['thresholds']['diverge_rel_l2']:.0e}",
         f"- 基线：无缺陷时全链路最大相对误差 {meta['baseline_max']:.1e}；同输入重复 {cfg['repeat']} 次数值{'逐位一致' if meta['deterministic'] else '不一致'}；耗时 {meta['secs']:.0f}s；"
         f"生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
         "## 一、五个缺陷的定位结果\n",
         "| 缺陷 | 模型级现象（logits max\\|Δ\\| / argmax 一致率 / 贪心续写） | 首发散点 | 二分探测的层号 | 根因确认 | 修复后回归 |",
         "|:---|:---|:---|:---|:---|:---:|"]
    for r in results:
        s = r["symptom"]
        L.append(f"| **{r['name']}**：{r['desc']} | {s['logits_max']:.1e} / {s['argmax_agree']:.0%} / {s['greedy_ok']}/{s['greedy_n']} | "
                 f"{r['located']}（相对误差 {r['rel_l2']:.1e}）{'' if r['hit'] else '，预期 ' + r['expected']} | {r['probed']} | "
                 f"{'；'.join(r['causes'])} | {'✅ ' + format(r['after'], '.1e') if r['reg_ok'] else '❌'} |")
    L.append("\n## 二、逐例定位报告\n")
    for i, r in enumerate(results, 1):
        s = r["symptom"]
        L.append(f"### 缺陷 {i}：{r['name']}——{r['desc']}\n")
        L.append(f"- **现象**：logits 最大偏差 {s['logits_max']:.2e}，argmax 一致率 {s['argmax_agree']:.0%}，"
                 f"贪心续写 {s['greedy_ok']}/{s['greedy_n']} 条与参考一致"
                 + (f"（首个分歧：被测「{s['first_diff'][0]}」vs 参考「{s['first_diff'][1]}」）" if s["first_diff"] else ""))
        L.append(f"- **首发散点**：{r['located']}，相对 L2 误差 {r['rel_l2']:.2e}；二分依次探测第 {r['probed']} 层，共 {len(r['probed'])} 次就锁定首层")
        L.append("- **层内对拍**（该层各子模块输出的相对 L2 误差）：" + "，".join(f"{k} {v:.1e}" for k, v in r["inside"].items()))
        for c in r["causes"]:
            L.append(f"- **根因确认**：{c}")
        L.append(f"- **修复与回归**：撤掉缺陷后全链路最大相对误差 {r['after']:.1e}，{'回到基线' if r['reg_ok'] else '未回到基线'}\n")
    low = next((r for r in results if r["name"] == "layer_lowprec"), None)
    L.append("## 三、要记住的事实\n")
    if low and "attn" in low["inside"]:
        L.append(f"1. **只看层输出会漏掉子模块级的缺陷**：「单层降精度」在 {low['located']} 上发散 {low['inside']['attn']:.1e}，"
                 f"传到该层输出只剩 {low['inside'].get('output', float('nan')):.1e}"
                 "——残差流把注意力分支的偏差稀释了。对拍要下沉到子模块，阈值才设得紧。")
    L.append("2. **整体平移位置编号对无缓存的前向不可见**：RoPE 只依赖相对位置，所有位置一起加 1，注意力分数一个都不变。"
             "「位置偏移」这类缺陷要带 KV cache 的 decode 路径（prefill 与 decode 的位置编号不一致）才测得出来，所以这里的第一个缺陷换成 base 配错。")
    L.append("3. **二分的前提是发散单调向后传播**：28 层二分只要 5 次探测；脚本每次都用线性扫描核对二分结果，前提不成立会直接断言失败。")
    q = next((r for r in results if r["name"] == "quant_scale"), None)
    if q:
        L.append(f"4. **量化本身的误差与 scale 用错的落点相同**：都首发散在 {q['located']}。区分靠权重审计——"
                 "拿参考权重按精确 scale 走一遍 int8，再看被测权重是它的多少倍。")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

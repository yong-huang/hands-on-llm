"""实验 11 主程序：BlockManager 压测、分页/朴素 parity、乱序 block table 单测。

验收（docs/llm_engine_dev.md 项目 11）：
  ① 分配/释放 10,000 次压测后空闲块数守恒（无泄漏、无重复）
  ② 分页 cache 与朴素 cache 的 greedy 输出 token 级一致
  ③ 单测覆盖逻辑块非连续排列时 attention 结果正确

用法：python paged_lab.py <模型目录> --out <报告.md> [--device mps]
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

from minivll.block_manager import BlockManager, PagedKVCache
from minivll.cache import KVCache
from minivll.model import load_model
from minivll.tokenizer import QwenTokenizer

PROMPT = ("请详细解释一下 PagedAttention 的设计动机、它解决的三种内存问题，"
          "以及与朴素连续缓存相比的取舍。")


def stress_10k(n_blocks: int = 64) -> dict:
    """万次随机分配/释放交错，最后全部释放，验证账目守恒。"""
    rng = random.Random(0)
    mgr = BlockManager(n_blocks)
    held: list[int] = []
    ops = 0
    for _ in range(10_000):
        if held and (rng.random() < 0.5 or len(held) == n_blocks):
            i = rng.randrange(len(held))
            mgr.free_block(held.pop(i))
        else:
            held.append(mgr.allocate())
        ops += 1
    for b in held:                       # 收尾：把还拿着的块全部归还
        mgr.free_block(b)
    audit = mgr.audit()
    return {"ops": ops, "conserved": mgr.n_free == n_blocks, "audit": audit}


@torch.no_grad()
def greedy_with(model, tok, ids: list[int], cache, max_new: int) -> list[int]:
    logits, cache = model.forward(ids, cache)
    stops = {tok.im_end_id, 151643}
    out: list[int] = []
    nxt = int(logits[0, -1].argmax())
    for _ in range(max_new):
        if nxt in stops:
            break
        out.append(nxt)
        logits, cache = model.forward([nxt], cache)
        nxt = int(logits[0, -1].argmax())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--blocks", type=int, default=256)
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    ok_all = True
    L = ["# engine 11 · PagedAttention 报告（BlockManager + 分页 KV）\n",
         f"- 设备 {device} · block_size 16 · 池 {args.blocks} 块 · K/V 双池分离\n"]

    # ---------- 验收 ①：万次压测守恒 ----------
    st = stress_10k(args.blocks)
    ok1 = st["conserved"] and st["audit"]["duplicates"] == 0 and st["audit"]["out_of_range"] == 0
    ok_all &= ok1
    L += ["## 验收 ①：分配/释放 10,000 次压测（账目守恒）", "",
          f"- 操作数 {st['ops']}，收尾全归还：{'✅ 守恒' if ok1 else '❌ 有泄漏'}"
          f"（audit = {st['audit']}）",
          "- 交错模式：50% 概率释放随机已持块 / 50% 分配（池满时强制释放），"
          "覆盖「先分后放、乱序归还、池满回收」三类路径\n"]

    # ---------- 验收 ③：乱序 block table 单测（先于 parity：结构正确才谈生成） ----------
    torch.manual_seed(0)
    mgr_t = BlockManager(args.blocks)
    pc = PagedKVCache(4, mgr_t, n_kv_heads=8, head_dim=128,
                      dtype=torch.float32, device="cpu")
    ref_cache = KVCache(4)
    # 构造乱序物理布局：先占 3 块制造空洞，再让目标序列的块落到不相邻物理块
    filler = [mgr_t.allocate() for _ in range(3)]
    tokens_per_blk = 16
    q = torch.randn(1, 8, 1, 128)                      # 单 token 分 32 步追加
    k = torch.randn(1, 8, 1, 128)
    k_all = torch.randn(1, 8, 1, 128)                  # update 契约：传「含历史的全量」
    for step in range(tokens_per_blk * 2 + 3):         # 35 token：跨 3 个逻辑块
        k_all = torch.cat((k_all, torch.randn(1, 8, 1, 128)), dim=2)
        pc.update(2, k_all, k_all)                     # 写第 2 层（v 恒等于 k，足够验证布局）
        ref_cache.update(2, k_all, k_all)
    kb, vb = pc.get(2)
    kr, vr = ref_cache.get(2)
    layout = pc.tables[2]
    scattered = layout != sorted(layout) and len(set(layout)) == len(layout)
    d = (kb - kr).abs().max().item()
    ok3 = torch.equal(kb, kr) and torch.equal(vb, vr) and scattered
    ok_all &= ok3
    for b in filler:                                    # 清理演示块
        mgr_t.free_block(b)
    L += ["## 验收 ③：乱序 block table 单测（层 2 · 35 token · 跨 3 块）", "",
          f"- 物理布局：{layout}（{'✅ 非连续' if scattered else '❌ 恰好连续'}），"
          f"空洞演示块 {filler} 已归还",
          f"- gather 结果 vs 朴素连续写入：k/v max diff = {d:.1e}，"
          f"{'✅ torch.equal 完全一致' if ok3 else '❌ 不一致'}",
          "- 因果注意力的读序由 block table 决定——物理块是否相邻不影响逻辑序列",
          ""]

    # ---------- 验收 ②：分页 vs 朴素 greedy parity ----------
    model, cfg = load_model(args.model_dir, dtype=torch.bfloat16, device=device)
    tok = QwenTokenizer(args.model_dir)
    ids = tok.encode(QwenTokenizer.build_chat_text(
        [{"role": "user", "content": PROMPT}], add_generation_prompt=True,
        enable_thinking=False))
    mgr = BlockManager(args.blocks)
    paged = PagedKVCache(len(model.layers), mgr, cfg["num_key_value_heads"],
                         cfg["head_dim"], dtype=torch.bfloat16, device=device)
    plain = KVCache(len(model.layers))
    out_paged = greedy_with(model, tok, ids, paged, 64)
    out_plain = greedy_with(model, tok, ids, plain, 64)
    ok2 = out_paged == out_plain
    ok_all &= ok2
    n_blocks_used = len(paged.tables[0])
    used_total = args.blocks - mgr.n_free
    paged.reset()
    reset_ok = mgr.n_free == args.blocks
    ok_all &= reset_ok
    L += ["## 验收 ②：分页 vs 朴素 greedy 输出一致（bf16）", "",
          f"- prompt {len(ids)} token（每层 {n_blocks_used} 个物理块 × 28 层 = "
          f"{used_total} 块）+ 贪心 64：两路各 {len(out_paged)} token，"
          f"{'✅ token 级一致' if ok2 else '❌ 有分歧'}",
          f"- reset 后空闲恢复：{mgr.n_free}/{args.blocks}，"
          f"{'✅ 全部归还（无泄漏）' if reset_ok else '❌ 有泄漏'}",
          f"- 回答开头：「{tok.decode(out_paged)[:48]}…」\n"]

    verdict = "✅ 全部断言通过" if ok_all else "❌ 存在失败"
    L += ["## 结论", "", verdict,
          "- 分页的价值序列：无预分配碎片（按 16 token 领块）→ 无逐步全量拷贝"
          "（写尾块槽位）→ 块可共享（实验 12 的 CoW 就在块粒度上做）。"
          "教学版的 gather 读取是简化，kernel 直读见 vLLM。"]
    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[paged_lab] 报告已写入 {args.out}")
    print(f"[paged_lab] {verdict}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())

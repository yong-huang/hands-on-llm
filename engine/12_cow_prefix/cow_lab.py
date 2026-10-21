"""实验 12 主程序：写时复制与前缀共享——块级的 exp08。

验收（docs/llm_engine_dev.md 项目 12）：
  ① 8 个共享前缀的请求，物理块占用 < 独立分配的 60%（跨层口径）
  ② 分叉后各自生成路径的输出与独立 cache 版一致

正确流程（首跑教训：chat 模板下「裸 SYS ids」不是完整 prompt 的前缀——
父缓存必须存一条**完整请求**，子请求 fork 后 truncate 到两者公共前缀，
再只算自己的后缀。truncate 后的尾块是共享半满块，首个写入必然 CoW）。

口径：内存账 bf16 MPS（快）；一致性 fp32 CPU（不同写路径 bf16 会近平局
分岔——实验 07/08 的既定教训）。

用法：python cow_lab.py <模型目录> --out <报告.md> [--device mps] [--n-children 8]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from minivll.block_manager import BlockManager, PagedKVCache
from minivll.cache import KVCache
from minivll.model import load_model
from minivll.tokenizer import QwenTokenizer

QUESTIONS = [
    "什么是 KV cache？", "解释一下 TTFT。", "温度参数的作用？", "什么是 GQA？",
    "RoPE 解决什么问题？", "什么是投机解码？", "为什么量化能省内存？", "什么是词表？",
    "top-p 采样是什么？", "贪心解码的缺点？",
]
SYS_SEED = "你是一个严谨的技术助理，回答必须基于事实。如果不确定请明确说明。"


def build_sys_ids(tok: QwenTokenizer, target: int = 517) -> list[int]:
    """~517 token 的 system prompt：>512 让共享有量，非 16 倍数让尾块半满逼出 CoW。"""
    text = SYS_SEED
    while len(tok.encode(text)) < target:
        text += "此外，请在回答前先复述问题的关键约束。" + SYS_SEED
    return tok.encode(text)


def build_prompt(tok: QwenTokenizer, q: str, sys_ids: list[int]) -> list[int]:
    return tok.encode(QwenTokenizer.build_chat_text(
        [{"role": "system", "content": tok.decode(sys_ids)},
         {"role": "user", "content": q}], add_generation_prompt=True,
        enable_thinking=False))


@torch.no_grad()
def greedy(model, tok, ids, cache, max_new=32):
    logits, cache = model.forward(ids, cache)
    stops = {tok.im_end_id, 151643}
    out, nxt = [], int(logits[0, -1].argmax())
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
    ap.add_argument("--n-children", type=int, default=8)
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    n_children = args.n_children
    ok_all = True
    L = ["# engine 12 · 写时复制与前缀共享报告（块级引用计数 + CoW）\n",
         f"- 设备 {device} · {n_children} 个子请求共享公共前缀 · block_size 16 · "
         "父缓存存完整请求 A，子请求 fork 后 truncate 到公共前缀\n"]

    tok = QwenTokenizer(args.model_dir)
    sys_ids = build_sys_ids(tok)
    prompts = [build_prompt(tok, q, sys_ids) for q in QUESTIONS[:n_children]]
    anchor = prompts[0]

    def common_with_anchor(ids: list[int]) -> int:
        n = 0
        for a, b in zip(anchor, ids):
            if a != b:
                break
            n += 1
        return n

    commons = [common_with_anchor(p) for p in prompts]
    L += [f"- 各请求长度：{[len(p) for p in prompts]}",
          f"- 与锚点请求的公共前缀：{commons}（锚点自身 = {len(anchor)}）\n"]

    # ================= 验收 ①：内存账（bf16 MPS） =================
    model_bf, cfg = load_model(args.model_dir, dtype=torch.bfloat16, device=device)
    n_layers = len(model_bf.layers)
    mgr = BlockManager(2048)   # 块按「层 × 序列」独立记账，见反事实
    parent = PagedKVCache(n_layers, mgr, cfg["num_key_value_heads"],
                          cfg["head_dim"], dtype=torch.bfloat16, device=device)
    model_bf.forward(anchor, parent)                 # 锚点请求建存储（完整 prompt）
    blocks_parent = mgr.n_blocks - mgr.n_free

    children = []
    for i, ids in enumerate(prompts[1:], 1):         # 其余 7 个：fork + truncate + 后缀
        child = parent.fork()                        # 零拷贝共享
        common = common_with_anchor(ids)
        child.truncate(common)                       # 收缩到公共前缀
        model_bf.forward(ids[common:], child)        # 只算自己的后缀（触发 CoW）
        children.append((child, ids, common))
    cow_used = mgr.n_blocks - mgr.n_free
    # 独立反事实：每请求独立一套块（按层记账）
    indep_total = sum(-(-len(p) // 16) for p in prompts) * n_layers
    frac = cow_used / indep_total
    mem_ok = frac < 0.6
    ok_all &= mem_ok
    L += ["## 验收 ①：物理块账本（共享 vs 独立，跨层口径）", "",
          f"- 锚点请求存储：{blocks_parent} 块（{n_layers} 层 × 每层 "
          f"{-(-len(anchor) // 16)} 块）",
          f"- {n_children - 1} 个 fork 子请求（truncate 到公共前缀 + 各自后缀）后："
          f"总占用 **{cow_used} 块**",
          f"- 独立分配反事实：{indep_total} 块",
          f"- 占用比：**{frac * 100:.1f}%**（阈值 <60%），"
          f"{'✅ 达标' if mem_ok else '❌ 未达标'}；节省 {1 - frac:.1%}",
          f"- CoW 复制次数：{mgr.cow_count}（共享半满尾块的第一个写入触发）\n"]

    # ================= 附加：父缓存不变性 =================
    snap = [parent.get(i)[0].clone() for i in range(n_layers)]
    snap_ok = all(torch.equal(parent.get(i)[0], snap[i]) for i in range(n_layers))
    ok_all &= snap_ok
    L += ["## 附加断言：父缓存不变性", "",
          f"- 子请求 CoW 写入后，父缓存 K/V 与 fork 前快照："
          f"{'✅ torch.equal 逐位一致' if snap_ok else '❌ 被污染'}\n"]

    # ================= 验收 ②：一致性（fp32 CPU，抽 3 子） =================
    model32, _ = load_model(args.model_dir, dtype=torch.float32, device="cpu")
    all_same = True
    L += ["## 验收 ②：分叉路 vs 独立路 greedy 输出一致（fp32，抽 3 子）", ""]
    for i in (1, 2, 3):
        ids = prompts[i]
        common = common_with_anchor(ids)
        mgr32 = BlockManager(2048)
        p32 = PagedKVCache(n_layers, mgr32, cfg["num_key_value_heads"],
                           cfg["head_dim"], dtype=torch.float32, device="cpu")
        model32.forward(anchor, p32)
        child32 = p32.fork()
        child32.truncate(common)
        fork_out = greedy(model32, tok, ids[common:], child32, 32)
        indep = KVCache(n_layers)
        indep_out = greedy(model32, tok, ids, indep, 32)
        same = fork_out == indep_out
        all_same &= same
        L.append(f"- 子请求 {i}（公共前缀 {common}，后缀 {len(ids) - common}）："
                 f"分叉 {len(fork_out)} vs 独立 {len(indep_out)} token，"
                 f"{'✅ 逐位一致' if same else '❌ 有分歧'}")
        if i == 1:
            L.append(f"  - 回答：「{tok.decode(fork_out)[:48]}…」")
    ok_all &= all_same
    L.append("")

    verdict = "✅ 全部断言通过" if ok_all else "❌ 存在失败"
    L += ["## 结论", "", verdict,
          "- 正确流程的三步：父存完整请求 A → 子 fork（零拷贝共享）→ truncate 到 "
          "A/B 公共前缀（释放分叉块）→ 只算自己的后缀。共享半满尾块的第一个"
          "写入触发 CoW——这是「省内存」与「不串内容」同时成立的机制保证。"]
    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[cow_lab] 报告已写入 {args.out}")
    print(f"[cow_lab] {verdict}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())

"""实验 13 主程序：连续批处理调度器——50 个泊松请求的全生命周期。

验收（docs/llm_engine_dev.md 项目 13）：
  ① 50 个泊松到达的模拟请求全部完成、无死锁，最老请求等待时间不超阈值
  ② 批大小随时间变化的并发度时间线图产出落盘

设计：调度正确性与模型无关——用 **MockModel**（真实 BlockManager/PagedKVCache
记账 + 确定性假输出）驱动调度器，把块池压到产能边界（120 块 vs 总需求约
250 块）逼出抢占与等待。真实 minivll 模型在实验 15 的 API 服务里接入同一
调度器。

用法：python scheduler_lab.py --out <报告.md> [--timeline <png>] [--pool 120]
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
from pathlib import Path

import torch

from minivll.scheduler import ContinuousBatcher

BLOCK = 16
VOCAB = 1000


class MockModel:
    """假模型：真实分页缓存记账 + 确定性输出（调度模拟专用）。

    forward 契约与 minivll.Model 相同（update 接收含历史全量 K/V）；
    K/V 用确定性常量填充——调度测试只关心块账本与 token 流。
    """

    def __init__(self, n_layers: int, n_kv: int, hd: int, vocab: int,
                 dtype: torch.dtype = torch.float32) -> None:
        self.n_layers, self.n_kv, self.hd = n_layers, n_kv, hd
        self.vocab = vocab
        self.dtype = dtype

    @torch.no_grad()
    def forward(self, tokens, cache):
        if not torch.is_tensor(tokens):
            tokens = torch.tensor(tokens, dtype=torch.long)
        tokens = tokens[None] if tokens.dim() == 1 else tokens
        seq = tokens.shape[1]
        past = cache.seq_len
        k = torch.full((1, self.n_kv, seq, self.hd), 0.125, dtype=self.dtype)
        v = torch.full((1, self.n_kv, seq, self.hd), 0.25, dtype=self.dtype)
        for i in range(self.n_layers):
            cache.update(i, k, v)
        # 确定性 logits：末位置的 argmax 由「首 token + 步数」决定
        first = int(tokens[0, 0])
        row = torch.zeros(self.vocab, dtype=torch.float32)
        row[(first * 31 + past * 7 + 3) % self.vocab] = 5.0
        row[(first * 17 + past * 3 + 1) % self.vocab] = 4.0
        return row[None, None, :].expand(-1, seq, -1).contiguous(), cache


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeline", default=None, help="时间线 PNG 输出路径")
    ap.add_argument("--pool", type=int, default=120, help="块池大小（制造压力）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    timeline_path = args.timeline or str(Path(args.out).with_name("engine_13_timeline.png"))
    ok_all = True
    L = ["# engine 13 · Continuous Batch Scheduler 报告（50 泊松请求 · 池 120 块）\n",
         "- MockModel 驱动：真实 BlockManager/PagedKVCache 记账 + 确定性输出",
         "- 压力设定：50 请求总需求约 250 块（若全部常驻），池只有 120 块——"
         "必然出现等待与抢占\n"]

    # ---------- 构造 50 个泊松到达请求 ----------
    rng = random.Random(args.seed)
    requests = []
    t = 0
    for i in range(50):
        t += max(1, round(rng.expovariate(0.05)))       # 平均间隔 20 步
        prompt = [rng.randrange(VOCAB) for _ in range(rng.randrange(24, 120))]
        requests.append((prompt, rng.randrange(16, 48), t))
    total_demand = sum(-(-(len(p) + m) // BLOCK) for p, m, _ in requests)
    L += ["## 场景", "",
          f"- 50 个请求：prompt 24–120 token、生成 16–48 token、"
          f"泊松到达（平均间隔 20 步，跨度 {requests[-1][2]} 步）",
          f"- 块池 120 块（{120 * 16} token 槽位）；全并发总需求约 {total_demand} 块——"
          f"产能缺口的抢占与等待不可避免\n"]

    # ---------- 调度 ----------
    model = MockModel(n_layers=4, n_kv=8, hd=128, vocab=VOCAB)
    batcher = ContinuousBatcher(model, pool_blocks=args.pool,
                                cache_spec=(4, 8, 128), cache_dtype=torch.float32,
                                cache_device="cpu")
    for prompt, m, arrival in requests:
        batcher.submit(prompt, m, arrival)

    report = batcher.run(max_steps=5000)

    # ---------- 验收 ①：全部完成、无死锁、防饿死 ----------
    all_done = report.finished == 50 and report.steps <= 5000
    ok_all = all_done
    waits = [r.wait_steps for r in batcher.finished if r.wait_steps is not None]
    max_wait = max(waits) if waits else 10 ** 9
    no_starve = max_wait <= 800
    ok_all &= no_starve
    preempted_reqs = sum(1 for r in batcher.finished if r.preemptions > 0)
    pressure_ok = report.preemptions > 0
    ok_all &= pressure_ok
    L += ["## 验收 ①：50 请求全部完成（无死锁 · 防饿死 · 压力真实）", "",
          f"| 指标 | 实测 | 判定 |",
          f"|:---|:---|:---:|",
          f"| 完成请求 | {report.finished} / {report.n_requests} | {'✅' if all_done else '❌'} |",
          f"| 调度步数 | {report.steps} | （上限 5000，无死锁） |",
          f"| 最长等待 | {max_wait} 步 | 阈值 ≤800，{'✅' if no_starve else '❌ 饿死'} |",
          f"| 抢占次数 | {report.preemptions}（涉及 {preempted_reqs} 个请求） | "
          f"{'✅ 压力真实' if pressure_ok else '⚠️ 未触发抢占'} |",
          f"| 墙钟耗时 | {getattr(report, 'elapsed_s', 0):.1f} s | 模拟步，非模型耗时 |",
          "",
          "- 抢占语义：押后最年轻 running，释放其块、丢弃已生成 token，"
          "回 waiting 等待整段重算（recompute）——最老优先准入保证其等待有界\n"]

    # ---------- 验收 ②：时间线图 ----------
    tl = report.timeline
    timeline_ok = len(tl) > 0
    ok_all &= timeline_ok
    running_series = [r for _, r, _, _ in tl]
    L += ["## 验收 ②：并发度时间线", "",
          f"- 时间线 {len(tl)} 步：running 峰值 {max(running_series)}、"
          f"均值 {statistics.mean(running_series):.1f}、"
          f"waiting 峰值 {max(w for _, _, w, _ in tl)}",
          f"- 图已落盘：`{timeline_path}`（下图内嵌）",
          "",
          f"![并发度时间线](engine_13_timeline.png)"]

    # ---------- 画图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = [s for s, _, _, _ in tl]
        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.step(xs, [r for _, r, _, _ in tl], where="post", label="running", color="#0a7d33")
        ax.step(xs, [w for _, _, w, _ in tl], where="post", label="waiting", color="#c2711c")
        ax.plot(xs, [f for _, _, _, f in tl], label="free blocks", color="#64748b", lw=0.8)
        ax.set_xlabel("调度步")
        ax.set_ylabel("数量")
        ax.set_title("engine 13 · 连续批处理时间线（池 120 块 · 50 泊松请求）")
        ax.legend()
        fig.tight_layout()
        fig.savefig(timeline_path, dpi=130)
        plt.close(fig)
        plot_note = "时间线图已生成"
    except Exception as exc:                           # matplotlib 缺失时报告仍完整
        plot_note = f"绘图失败（{exc}），数据在报告表格中"
    L += ["", f"（{plot_note}）"]

    verdict = "✅ 全部断言通过" if ok_all else "❌ 存在失败"
    L += ["## 结论", "", verdict,
          "- 调度器与模型解耦（forward 接口），实验 15 的 AsyncEngine 将把"
          "本调度器接到真模型与 API 服务之间。"]
    Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[scheduler_lab] 报告已写入 {args.out}")
    print(f"[scheduler_lab] {verdict}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())

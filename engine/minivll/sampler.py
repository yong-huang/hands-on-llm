"""实验 06 · 采样器全家桶：logit 处理器链 + 可复现采样。

贪心（argmax）之外的全部生成策略都在这里。链式架构：每个处理器只做一步
变换，Sampler 按固定顺序组合——顺序即语义（实验 02 语料里的口诀）：

    repetition penalty → temperature → top-k → top-p → min-p → multinomial

顺序为什么不能乱：temperature 是「缩放」（改变分布形状），top-k/top-p/min-p
是「裁剪」（决定候选集），裁剪必须在缩放之后（否则阈值随温度漂移）；
三项裁剪各自独立作用在上一级的候选集上；最后 multinomial 抽签。
inference 线实验 03 测过的行为（为什么中文贵、top-p 默认值），这里全部亲手实现。

可复现性：采样用 torch.Generator(manual_seed)，同种子同参数连跑结果逐 token
一致（验收①）；temperature=1 且全裁剪关闭时等价于从原始分布抽——
把它关成 argmax 的路径是 top_p→0 / top_k=1（验收③）。
"""
from __future__ import annotations

import torch

NEG_INF = -torch.inf


# ---- 五个处理器：输入 logits [vocab]，返回裁剪/缩放后的 logits -----------------

def repetition_penalty_logits(logits: torch.Tensor, seen_ids: set[int],
                              penalty: float) -> torch.Tensor:
    """出现过的 token：正分 /penalty、负分 ×penalty（双向压制，HF 同款公式）。

    单向「只罚正分」会鼓励模型刻意选负分词复读，双向才是正确姿势。
    """
    if penalty == 1.0 or not seen_ids:
        return logits
    out = logits.clone()
    ids = torch.tensor(sorted(seen_ids), device=logits.device)
    vals = out[ids]
    out[ids] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return out


def temperature_logits(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """除以温度：t<1 分布更尖（保守），t>1 更平（发散）。t=1 原样返回。"""
    if temperature == 1.0:
        return logits
    return logits / temperature


def top_k_logits(logits: torch.Tensor, k: int) -> torch.Tensor:
    """只保留打分最高的 k 个。k=0 关闭；k=1 退化为贪心。"""
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    thresh = torch.topk(logits, k).values[-1]
    return torch.where(logits < thresh, NEG_INF, logits)


def top_p_logits(logits: torch.Tensor, p: float) -> torch.Tensor:
    """核采样：保留「累积概率刚达到 p」的最小候选集（至少含 top-1）。

    实现：降序排累积概率，第 i 个被裁当且仅当「它之前的累积」已 ≥ p
    ——即它对凑够 p 已无贡献。p→0 时只剩 top-1（退化贪心，验收③）。
    """
    if p >= 1.0:
        return logits
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cum = torch.cumsum(sorted_probs, dim=-1)
    # 前缀和（不含自身）已达 p → 裁掉；top-1 的前缀和是 0，永不裁
    keep = (cum - sorted_probs) < p
    drop_mask = torch.zeros_like(keep)
    drop_mask.scatter_(0, sorted_idx, ~keep)
    return logits.masked_fill(drop_mask, NEG_INF)


def min_p_logits(logits: torch.Tensor, min_p: float) -> torch.Tensor:
    """只保留 prob ≥ min_p × top1_prob 的 token。

    与 top-p 的区别：锚点是「最强候选的概率」而不是累积和——top 分布很尖时
    自动收紧、很平时自动放宽，是 2024 后各引擎的默认新增项。
    """
    if min_p <= 0.0:
        return logits
    probs = torch.softmax(logits, dim=-1)
    thresh = probs.max() * min_p
    return torch.where(probs < thresh, NEG_INF, logits)


class Sampler:
    """按固定顺序组合处理器，持有可复现的随机流。

    用法：
        s = Sampler(temperature=0.7, top_p=0.9, seed=42)
        s.observe(prompt_token_ids)            # repetition penalty 的统计口径
        nxt = s.step(logits_row)               # 抽一个 token id
    """

    ORDER = ("repetition_penalty", "temperature", "top_k", "top_p", "min_p")

    def __init__(self, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                 min_p: float = 0.0, repetition_penalty: float = 1.0,
                 seed: int | None = None, device: str | None = None) -> None:
        self.temperature, self.top_k, self.top_p = temperature, top_k, top_p
        self.min_p, self.repetition_penalty = min_p, repetition_penalty
        self.enabled = [name for name in self.ORDER if self._on(name)]
        dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.gen = torch.Generator(device=dev)
        if seed is not None:
            self.gen.manual_seed(seed)
        self.seen: set[int] = set()

    def _on(self, name: str) -> bool:
        return {"repetition_penalty": self.repetition_penalty != 1.0,
                "temperature": self.temperature != 1.0,
                "top_k": self.top_k > 0,
                "top_p": 0.0 < self.top_p < 1.0,
                "min_p": self.min_p > 0.0}[name]

    def observe(self, ids) -> None:
        """把 prompt（及后续产出）纳入 repetition penalty 的统计。"""
        self.seen.update(int(i) for i in ids)

    def process(self, logits: torch.Tensor) -> torch.Tensor:
        """跑完整条链，返回处理后的 logits（单测逐处理器对照用）。"""
        if self.repetition_penalty != 1.0:
            logits = repetition_penalty_logits(logits, self.seen, self.repetition_penalty)
        if self.temperature != 1.0:
            logits = temperature_logits(logits, self.temperature)
        if self.top_k > 0:
            logits = top_k_logits(logits, self.top_k)
        if 0.0 < self.top_p < 1.0:
            logits = top_p_logits(logits, self.top_p)
        if self.min_p > 0.0:
            logits = min_p_logits(logits, self.min_p)
        return logits

    def step(self, logits: torch.Tensor) -> int:
        """处理 + 抽签，返回 token id。贪心路径（全关闭）等价 argmax。"""
        row = self.process(logits)
        if not self.enabled:
            return int(row.argmax())
        probs = torch.softmax(row, dim=-1)
        return int(torch.multinomial(probs, 1, generator=self.gen))

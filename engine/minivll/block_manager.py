"""实验 11 · PagedAttention——BlockManager 与分页 KV 缓存（⛓️ 第三阶段集成点之一）。

要解决的问题：朴素 KVCache 每步 `torch.cat` 全量历史——每追加 1 个 token
就把整个缓存拷贝一遍（拷贝量随长度线性增长）；更传统的做法是「按最大长度
预分配一整块连续内存」，又造成内部碎片（没用满）与外部碎片（大小固定难共享）。

PagedAttention（vLLM 的核心机制）把缓存切成固定大小的**物理块**：
    - BlockManager：块池 + free 列表，allocate/free 都是 O(1)；
    - PagedKVCache：block table（逻辑块序 → 物理块号）驱动的读写，
      新 token 写进当前尾块的剩余槽位，写满就从池里再领一块。
内存按 16 token 的粒度按需领取——既无预分配碎片，也无逐步全量拷贝。

K 与 V 各有一条独立的物理池（k 池 / v 池）——首版的教训是共用一个池时
v 写入会覆盖同段的 k。

教学简化（诚实边界）：vLLM 的 kernel 用 block table 直接寻址读取；
本版的 `get()` 在读取时把物理块 gather 成连续张量再交给注意力——
存储已分页、读取仍聚拢，机制可见而成本略高。
"""
from __future__ import annotations

import torch

BLOCK_SIZE = 16


class BlockManager:
    """物理块池的账本：只管 id 的分配与回收，不持有张量。

    独立于张量池设计是有意的——压测（万次分配/释放）不需要真张量，
    内存守恒的证明只需要 free 列表的记账正确。
    """

    def __init__(self, n_blocks: int) -> None:
        if n_blocks <= 0:
            raise ValueError("n_blocks 必须为正")
        self.n_blocks = n_blocks
        self.free = list(range(n_blocks))       # free 列表：栈式复用（LIFO 局部性好）
        self.refs: dict[int, int] = {}          # 块号 → 引用计数（实验 12：共享的前提）

    def allocate(self) -> int:
        if not self.free:
            raise MemoryError(f"块池已耗尽（{self.n_blocks} 块全在用）")
        bid = self.free.pop()
        self.refs[bid] = 1
        return bid

    def acquire(self, block_id: int) -> None:
        """共享引用：引用计数 +1（fork 时对父块逐个调用）。"""
        self.refs[block_id] = self.refs.get(block_id, 0) + 1

    def release(self, block_id: int) -> None:
        """引用计数 −1；归零才回 free 列表——被共享的块不能被一方释放。"""
        if not 0 <= block_id < self.n_blocks:
            raise ValueError(f"块号 {block_id} 越界（0..{self.n_blocks - 1}）")
        refs = self.refs.get(block_id, 0)
        if refs <= 0:
            raise ValueError(f"块 {block_id} 引用计数为 {refs}——重复释放")
        if refs == 1:
            del self.refs[block_id]
            self.free.append(block_id)
        else:
            self.refs[block_id] = refs - 1

    # free_block = release 的旧名（实验 11 兼容；无共享时语义不变）
    free_block = release

    @property
    def n_free(self) -> int:
        return len(self.free)

    def audit(self) -> dict:
        """账目体检：空闲数、有无重复、有无越界 id。"""
        return {"n_free": len(self.free), "duplicates": len(self.free) - len(set(self.free)),
                "out_of_range": sum(1 for b in self.free if not 0 <= b < self.n_blocks)}


class PagedKVCache:
    """分页 KV 缓存：对外接口与 KVCache 相同（get/update/seq_len/reset），
    内部按块写入 k/v 两条物理池。

    update 的契约注释（实验 07 的教训）：接收的 k/v 是「含历史的全量」，
    内部只把**超出本层已写长度的尾部**写入块——拼接语义由 Attention 承担，
    这里绝不再 cat 一次。
    """

    def __init__(self, n_layers: int, manager: BlockManager, n_kv_heads: int,
                 head_dim: int, block_size: int = BLOCK_SIZE,
                 dtype: torch.dtype = torch.bfloat16,
                 device: str | torch.device = "cpu") -> None:
        self.n_layers = n_layers
        self.manager = manager
        self.block_size = block_size
        self.n_kv = n_kv_heads
        self.head_dim = head_dim
        self.dtype, self.device = dtype, device
        shape = (n_layers, manager.n_blocks, n_kv_heads, block_size, head_dim)
        self.pool_k = torch.zeros(shape, dtype=dtype, device=device)
        self.pool_v = torch.zeros(shape, dtype=dtype, device=device)
        self.tables: list[list[int]] = [[] for _ in range(n_layers)]  # 逻辑块序 → 物理块号
        # 每层独立的已写长度——跨层共享一个 _len 会让第 0 层之后的 update
        # 被「new_len <= _len」卫语句整层吞掉（首跑实测的隐藏 bug）
        self.written = [0] * n_layers

    def _ensure_block(self, layer: int, logical_blk: int) -> int:
        while len(self.tables[layer]) <= logical_blk:
            self.tables[layer].append(self.manager.allocate())
        return self.tables[layer][logical_blk]

    def _cower_block(self, layer: int, logical_blk: int) -> None:
        """写时复制：目标块被共享（ref>1）时，复制一份私有副本再写——
        否则同一段 K/V 会同时出现在父与兄弟序列里（内容污染）。"""
        bid = self.tables[layer][logical_blk]
        if self.manager.refs.get(bid, 1) <= 1:
            return
        new_bid = self.manager.allocate()
        self.pool_k[layer, new_bid] = self.pool_k[layer, bid]
        self.pool_v[layer, new_bid] = self.pool_v[layer, bid]
        self.manager.release(bid)
        self.manager.cow_count = getattr(self.manager, "cow_count", 0) + 1                    # 本方放弃共享引用
        self.tables[layer][logical_blk] = new_bid

    def fork(self) -> "PagedKVCache":
        """从当前缓存分叉：子缓存共享全部物理块（引用计数 +1），零拷贝。"""
        child = PagedKVCache.__new__(PagedKVCache)
        child.n_layers = self.n_layers
        child.manager = self.manager
        child.block_size = self.block_size
        child.n_kv, child.head_dim = self.n_kv, self.head_dim
        child.dtype, child.device = self.dtype, self.device
        child.pool_k, child.pool_v = self.pool_k, self.pool_v
        child.tables = [list(t) for t in self.tables]
        for layer in range(self.n_layers):
            for bid in child.tables[layer]:
                self.manager.acquire(bid)
        child.written = list(self.written)
        return child

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """把 k/v 的「本层已写长度之后的尾部」写入本层物理块（k 池与 v 池分离）。"""
        new_len = k.shape[2]
        cur = self.written[layer]
        if new_len <= cur:
            return
        seg_k = k[:, :, cur:]                                    # [1, nkv, new, hd]
        seg_v = v[:, :, cur:]
        pos, wrote, total = cur, 0, new_len - cur
        while wrote < total:
            logical_blk, offset = divmod(pos, self.block_size)
            take = min(self.block_size - offset, total - wrote)
            if offset < self.block_size and logical_blk < len(self.tables[layer]):
                self._cower_block(layer, logical_blk)    # 写共享块前先复制（CoW）
            bid = self._ensure_block(layer, logical_blk)
            self.pool_k[layer, bid, :, offset:offset + take] = seg_k[0, :, wrote:wrote + take]
            self.pool_v[layer, bid, :, offset:offset + take] = seg_v[0, :, wrote:wrote + take]
            pos += take
            wrote += take
        self.written[layer] = new_len

    def get(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """gather：按 block table 拼接物理块，**最后一块截断到本层已写长度**——
        物理块是 16 槽一领的，未写满的槽位（零）不是历史的一部分。"""
        if not self.tables[layer]:
            return None, None
        n_full, tail = divmod(self.written[layer], self.block_size)
        kb_list, vb_list = [], []
        for idx, bid in enumerate(self.tables[layer]):
            if idx < n_full:
                kb_list.append(self.pool_k[layer, bid].unsqueeze(0))
                vb_list.append(self.pool_v[layer, bid].unsqueeze(0))
            elif tail:
                kb_list.append(self.pool_k[layer, bid, :, :tail].unsqueeze(0))
                vb_list.append(self.pool_v[layer, bid, :, :tail].unsqueeze(0))
        return torch.cat(kb_list, dim=2), torch.cat(vb_list, dim=2)

    @property
    def seq_len(self) -> int:
        return self.written[0]

    def truncate(self, n: int) -> None:
        """把缓存截断到前 n 个 token（exp08 前缀收敛的块级版）。

        释放 n 之后的块（引用计数 −1），保留的尾块由 get() 的截断逻辑
        挡住未写槽位——共享块只减引用、不复制。"""
        if n >= self.seq_len:
            return
        n = max(n, 0)
        for layer in range(self.n_layers):
            keep_blocks = -(-n // self.block_size)          # ceil
            for bid in self.tables[layer][keep_blocks:]:
                self.manager.release(bid)
            self.tables[layer] = self.tables[layer][:keep_blocks]
            self.written[layer] = n

    def reset(self) -> None:
        """释放本缓存占用的全部物理块。"""
        for layer in range(self.n_layers):
            for bid in self.tables[layer]:
                self.manager.release(bid)
            self.tables[layer] = []
        self.written = [0] * self.n_layers

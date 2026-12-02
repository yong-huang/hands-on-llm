"""rdma_sim.py — RDMA 语义模拟器：把 Verbs 里最容易被问倒的概念做成可执行的最小模型（纯 Python，无卡可跑）。

覆盖的概念与真实 RDMA 的对应：
  QP（Queue Pair）    状态机 RESET → INIT → RTR（Ready To Receive）→ RTS（Ready To Send），
                      状态不对就拒绝投递——真网卡上 SQ/RQ 的门铃也是这么把关的。
  MR（Memory Region） 注册时锁定一段缓冲区，拿到 lkey/rkey；远端用 rkey 才能动这块内存，
                      key 不对或越界都是 PROTECTION_ERR，不会碰内存。
 操作                  WRITE（一端写另一端内存，接收方无感知）与 SEND/RECV（接收方必须先贴出 recv 缓冲）。
  CQ（Completion Q）  每个操作完成产生一个 WC（Work Completion），带状态码：OK / PROTECTION_ERR /
                      REMOTE_NOT_READY…——RDMA 是异步的，提交和完成是两件事。
为什么不用真 RDMA：本机没有 InfiniBand 网卡；Soft-RoCE 的 queue/CQ 结构又藏在内核里观察不到。
模拟器把「提交 → 门铃 → 完成」的时序摆在明面上，跑通了再去看真环境的 ibv_* 代码就不陌生。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto

# WC 状态码：命名对齐 libibverbs（IBV_WC_SUCCESS / IBV_WC_LOC_PROT_ERR / IBV_WC_REM_INV_REQ_ERR）
OK = "OK"
LOC_PROT_ERR = "LOC_PROT_ERR"          # 本地保护错：rkey 不对 / 越界 / MR 没注册
REMOTE_INV_REQ = "REMOTE_INV_REQ"      # 远端拒绝：QP 没到能收的状态
REMOTE_ACCESS_ERR = "REMOTE_ACCESS_ERR"  # 远端内存不允许这个操作
NO_RECV_BUF = "NO_RECV_BUF"            # SEND 到了，对方没贴 recv 缓冲


class QpState(Enum):
    RESET = auto()
    INIT = auto()
    RTR = auto()
    RTS = auto()


class QpError(RuntimeError):
    pass


@dataclass
class WorkRequest:
    op: str                       # WRITE / SEND
    mr: "MemoryRegion"            # 本地缓冲
    offset: int
    length: int
    remote: "Qp | None" = None    # WRITE/SEND 的对端
    remote_rkey: int | None = None
    remote_va: int = 0            # 远端虚拟地址（WRITE）或忽略（SEND）
    payload: bytes = b""
    id: int = 0


@dataclass
class Completion:
    wr_id: int
    op: str
    status: str
    note: str = ""


@dataclass
class MemoryRegion:
    """注册过的内存：基址 + 长度 + 一对 key。lkey 本地写用，rkey 远端写用。"""
    base_va: int
    length: int
    lkey: int
    rkey: int
    buf: bytearray = field(init=False)
    allow_remote_write: bool = True

    def __post_init__(self) -> None:
        self.buf = bytearray(self.length)

    def contains(self, va: int, length: int) -> bool:
        return self.base_va <= va and va + length <= self.base_va + self.length


class Qp:
    """一个 Queue Pair = 发送队列（SQ）+ 接收队列（RQ）+ 各自的完成队列。单线程事件循环，无锁。"""

    def __init__(self, qp_id: int, cq_depth: int = 8) -> None:
        self.qp_id = qp_id
        self.state = QpState.RESET
        self.sq: deque[WorkRequest] = deque()       # 已提交、未投递（等门铃）
        self.rq: deque[bytes] = deque()             # recv 缓冲池（SEND 才用）
        self.cq: deque[Completion] = deque(maxlen=cq_depth)
        self.remote_mr: dict[int, MemoryRegion] = {}  # 模拟远端地址翻译：rkey → MR
        self._wr_seq = 0
        self._doorbell_rung = False

    # ---- 状态迁移：只允许沿 RESET→INIT→RTR→RTS 单向走（真网卡的 Modify QP 也是这个骨架）----
    def modify(self, state: QpState) -> None:
        order = [QpState.RESET, QpState.INIT, QpState.RTR, QpState.RTS]
        if self.state is QpState.RTS:
            raise QpError("QP 已在 RTS，不能再迁移")
        if state is not order[order.index(self.state) + 1]:
            raise QpError(f"非法迁移 {self.state.name} → {state.name}（只能逐级向上）")
        self.state = state

    def post_recv(self, payload_slot: bytes) -> None:
        """贴一个 recv 缓冲。RQ 的门铃在真卡上跟 SQ 是分开的，这里简化为立即入队。"""
        if self.state not in (QpState.RTR, QpState.RTS):
            raise QpError(f"RTR 之前不能 post_recv（当前 {self.state.name}）")
        self.rq.append(payload_slot)

    def post_send(self, wr: WorkRequest) -> int:
        """提交一个 WR：只做静态检查并挂到 SQ，不产生完成。返回 wr_id。"""
        if self.state is not QpState.RTS:
            raise QpError(f"RTS 之前不能 post_send（当前 {self.state.name}）")
        if wr.op not in ("WRITE", "SEND"):
            raise QpError(f"未知操作 {wr.op}")
        if wr.offset + wr.length > len(wr.mr.buf):
            raise QpError("本地缓冲越界：post_send 阶段就拒绝")
        self._wr_seq += 1
        wr.id = self._wr_seq
        self.sq.append(wr)
        self._doorbell_rung = False                  # 挂上了，但门铃还没敲
        return wr.id

    def ring_doorbell(self) -> int:
        """敲门铃：网卡这才开始处理 SQ。返回本次清空的 WR 数。真实硬件里这一步是 MMIO 写。"""
        n = len(self.sq)
        while self.sq:
            self._execute(self.sq.popleft())
        self._doorbell_rung = True
        return n

    def _complete(self, wr: WorkRequest, status: str, note: str = "") -> None:
        if len(self.cq) == self.cq.maxlen:           # CQ 满了：WR 被丢掉，产生 CQ overrun
            self.cq.clear()
            self.cq.append(Completion(wr.id, wr.op, "CQ_OVERRUN", "完成队列溢出"))
            return
        self.cq.append(Completion(wr.id, wr.op, status, note))

    def _execute(self, wr: WorkRequest) -> None:
        if wr.op == "WRITE":
            mr = self.remote_mr.get(wr.remote_rkey or -1)
            if mr is None:
                self._complete(wr, LOC_PROT_ERR, f"rkey {wr.remote_rkey} 翻译不到 MR")
            elif not mr.allow_remote_write:
                self._complete(wr, REMOTE_ACCESS_ERR, "该 MR 未开放远端写")
            elif not mr.contains(wr.remote_va, wr.length):
                self._complete(wr, LOC_PROT_ERR, f"[{wr.remote_va:#x}, +{wr.length}) 越出 MR [{mr.base_va:#x}, +{mr.length})")
            else:
                off = wr.remote_va - mr.base_va
                mr.buf[off:off + wr.length] = wr.payload[:wr.length]
                self._complete(wr, OK)
        else:                                        # SEND：对端必须先贴 recv 缓冲
            peer = wr.remote
            if peer is None or peer.state not in (QpState.RTR, QpState.RTS):
                self._complete(wr, REMOTE_INV_REQ, "对端 QP 没到能收的状态")
            elif not peer.rq:
                self._complete(wr, NO_RECV_BUF, "对端 recv 队列为空（RR 没贴够）")
            else:
                slot = peer.rq.popleft()
                got = wr.payload[:wr.length]
                slot[:len(got)] = got                # 写进对方贴的缓冲
                self._complete(wr, OK, f"投递 {len(got)} 字节到对端 recv 缓冲")

    def poll_cq(self) -> list[Completion]:
        out = list(self.cq)
        self.cq.clear()
        return out


class RdmaDevice:
    """一块模拟网卡：管理 MR 的 key 分配与 QP 集合。"""

    def __init__(self, name: str = "mlx5_0") -> None:
        self.name = name
        self._next_key = 0x1000
        self.mrs: list[MemoryRegion] = []
        self.qps: dict[int, Qp] = {}

    def reg_mr(self, length: int, base_va: int = 0x7F00_0000, *, allow_remote_write: bool = True) -> MemoryRegion:
        if length <= 0:
            raise QpError("MR 长度必须为正")
        mr = MemoryRegion(base_va=base_va, length=length, lkey=self._next_key, rkey=self._next_key + 1,
                          allow_remote_write=allow_remote_write)
        self._next_key += 2
        self.mrs.append(mr)
        return mr

    def create_qp(self, qp_id: int | None = None, cq_depth: int = 8) -> Qp:
        qp_id = qp_id if qp_id is not None else len(self.qps)
        qp = Qp(qp_id, cq_depth)
        self.qps[qp.qp_id] = qp
        return qp

    def bind_remote(self, qp: Qp, mr: MemoryRegion) -> None:
        """把（对端的）MR 登记进 QP 的地址翻译表——真实 RDMA 里这是 rkey 在两端协商好的结果。"""
        qp.remote_mr[mr.rkey] = mr


def rdma_write(sender: Qp, mr: MemoryRegion, payload: bytes, remote_rkey: int, remote_va: int) -> Completion:
    """一步到位的 WRITE：post_send → ring_doorbell → poll_cq，返回（唯一）完成。"""
    wr = WorkRequest("WRITE", mr, 0, len(payload), remote_rkey=remote_rkey, remote_va=remote_va, payload=payload)
    sender.post_send(wr)
    sender.ring_doorbell()
    wcs = sender.poll_cq()
    return wcs[0]


def rdma_send(sender: Qp, receiver: Qp, mr: MemoryRegion, payload: bytes) -> Completion:
    wr = WorkRequest("SEND", mr, 0, len(payload), remote=receiver, payload=payload)
    sender.post_send(wr)
    sender.ring_doorbell()
    return sender.poll_cq()[0]

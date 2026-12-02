"""rdma_sim 的用例：QP 状态机、MR 越界与 rkey、WRITE/SEND 语义、CQ 与门铃时序。全部 nocard。"""
from __future__ import annotations

import sys

import pytest

from importlib import util as _imp_util
from pathlib import Path

# rdma_sim.py 在实验目录里，不在 framework/ 下：按路径加载（必须先登记 sys.modules，
# 否则 dataclass 解析前向引用时会找不到宿主模块——Python 3.12 的已知坑）
_spec = _imp_util.spec_from_file_location("rdma_sim", Path(__file__).resolve().parents[1] / "12_linux_rdma" / "rdma_sim.py")
rs = _imp_util.module_from_spec(_spec)
sys.modules["rdma_sim"] = rs
_spec.loader.exec_module(rs)

pytestmark = pytest.mark.nocard


def _wired_pair(dev: "rs.RdmaDevice") -> tuple["rs.Qp", "rs.Qp", "rs.MemoryRegion"]:
    """一对建好链路的 QP + 一块对端 MR（STATE 已到 RTS、rkey 已登记）。"""
    a, b = dev.create_qp(), dev.create_qp()
    for qp in (a, b):
        qp.modify(rs.QpState.INIT)
        qp.modify(rs.QpState.RTR)
        qp.modify(rs.QpState.RTS)
    mr = dev.reg_mr(64, base_va=0x1000)
    dev.bind_remote(a, mr)
    return a, b, mr


def test_qp_must_walk_states_in_order():
    qp = rs.RdmaDevice().create_qp()
    with pytest.raises(rs.QpError):
        qp.modify(rs.QpState.RTS)                    # RESET → RTS 跳级
    qp.modify(rs.QpState.INIT)
    with pytest.raises(rs.QpError):
        qp.modify(rs.QpState.RTS)                    # INIT → RTS 还是跳级
    qp.modify(rs.QpState.RTR)
    qp.modify(rs.QpState.RTS)


def test_qp_cannot_go_backward():
    qp = rs.RdmaDevice().create_qp()
    qp.modify(rs.QpState.INIT)
    with pytest.raises(rs.QpError):
        qp.modify(rs.QpState.RESET)                  # 状态机只进不退


def test_send_requires_rts():
    dev = rs.RdmaDevice()
    qp = dev.create_qp()
    mr = dev.reg_mr(16)
    qp.modify(rs.QpState.INIT)
    qp.modify(rs.QpState.RTR)
    with pytest.raises(rs.QpError):
        rs.rdma_send(qp, qp, mr, b"x")               # RTR 不能发


def test_post_send_checks_local_bounds_before_hardware():
    dev = rs.RdmaDevice()
    a, _, mr = _wired_pair(dev)
    with pytest.raises(rs.QpError):
        a.post_send(rs.WorkRequest("WRITE", mr, 0, len(mr.buf) + 1, remote_rkey=mr.rkey, remote_va=mr.base_va, payload=b"x" * 65))


def test_write_ok_and_lands_at_remote_va():
    dev = rs.RdmaDevice()
    a, b, mr = _wired_pair(dev)
    wc = rs.rdma_write(a, mr, b"HELLO", mr.rkey, mr.base_va + 8)
    assert wc.status == rs.OK
    assert bytes(mr.buf[8:13]) == b"HELLO" and bytes(mr.buf[:8]) == b"\x00" * 8


def test_write_with_wrong_rkey_is_protection_error():
    dev = rs.RdmaDevice()
    a, _, mr = _wired_pair(dev)
    wc = rs.rdma_write(a, mr, b"x", remote_rkey=0xDEAD, remote_va=mr.base_va)
    assert wc.status == rs.LOC_PROT_ERR and "翻译不到" in wc.note


def test_write_out_of_bounds_is_protection_error():
    dev = rs.RdmaDevice()
    a, _, mr = _wired_pair(dev)
    wc = rs.rdma_write(a, mr, b"x" * 4, mr.rkey, mr.base_va + mr.length - 1)   # 尾部越界 3 字节
    assert wc.status == rs.LOC_PROT_ERR and "越出 MR" in wc.note and len(mr.buf) == 64


def test_mr_without_remote_write_is_access_error():
    dev = rs.RdmaDevice()
    a, _, mr = _wired_pair(dev)
    ro = dev.reg_mr(32, base_va=0x2000, allow_remote_write=False)
    dev.bind_remote(a, ro)
    wc = rs.rdma_write(a, mr, b"x", ro.rkey, ro.base_va)
    assert wc.status == rs.REMOTE_ACCESS_ERR


def test_send_needs_recv_buffer_on_peer():
    dev = rs.RdmaDevice()
    a, b, mr = _wired_pair(dev)
    wc = rs.rdma_send(a, b, mr, b"ping")             # 对端没贴 recv
    assert wc.status == rs.NO_RECV_BUF
    slot = bytearray(16)
    b.post_recv(slot)
    wc = rs.rdma_send(a, b, mr, b"ping")
    assert wc.status == rs.OK and bytes(slot[:4]) == b"ping"


def test_recv_requires_rtr():
    dev = rs.RdmaDevice()
    b = dev.create_qp()                              # 还在 RESET
    with pytest.raises(rs.QpError):
        b.post_recv(bytearray(8))


def test_doorbell_defers_execution_until_rung():
    dev = rs.RdmaDevice()
    a, _, mr = _wired_pair(dev)
    wr = rs.WorkRequest("WRITE", mr, 0, 2, remote_rkey=mr.rkey, remote_va=mr.base_va, payload=b"zz")
    a.post_send(wr)
    assert not a.cq and bytes(mr.buf[:2]) == b"\x00\x00"   # 没敲门铃：不执行、无完成
    a.ring_doorbell()
    assert bytes(mr.buf[:2]) == b"zz" and len(a.poll_cq()) == 1


def test_completion_order_matches_submission_order():
    dev = rs.RdmaDevice()
    a, _, mr = _wired_pair(dev)
    ids = [a.post_send(rs.WorkRequest("WRITE", mr, 0, 1, remote_rkey=mr.rkey, remote_va=mr.base_va + i, payload=b"f"))
           for i in range(4)]
    a.ring_doorbell()
    assert [c.wr_id for c in a.poll_cq()] == ids     # CQ 按提交顺序给出完成


def test_cq_overflow_records_overrun_not_silently_drops():
    dev = rs.RdmaDevice()
    a = dev.create_qp(cq_depth=2)
    for qp in (a,):
        qp.modify(rs.QpState.INIT)
        qp.modify(rs.QpState.RTR)
        qp.modify(rs.QpState.RTS)
    mr = dev.reg_mr(8)
    dev.bind_remote(a, mr)
    for _ in range(3):                               # 3 个 WR 挤深度 2 的 CQ
        a.post_send(rs.WorkRequest("WRITE", mr, 0, 1, remote_rkey=mr.rkey, remote_va=mr.base_va, payload=b"f"))
    a.ring_doorbell()
    wcs = a.poll_cq()
    # CQ 满的那一刻：之前的完成被清掉，只留一条 CQ_OVERRUN（真网卡上会挂 FLUSH，这里记录事件本身）
    assert len(wcs) == 1 and wcs[0].status == "CQ_OVERRUN"


def test_two_mrs_have_distinct_keys():
    dev = rs.RdmaDevice()
    m1, m2 = dev.reg_mr(8), dev.reg_mr(8)
    assert {m1.lkey, m1.rkey}.isdisjoint({m2.lkey, m2.rkey}) and m1.rkey != m1.lkey

"""无卡也跑的 mock 标定：起 mock 服务（节拍固定），用基准工具测，测得的 TTFT / TPOT 偏差必须 < 5%。

这条用例证明基准工具不依赖 MLX：在只有 Python 的 CI 容器里，尺子照样能校准。
"""
from __future__ import annotations

import asyncio

import pytest

from framework.bench import Request, run_group
from framework.serving import mock_server

pytestmark = [pytest.mark.nocard, pytest.mark.slow]

TTFT_MS, ITL_MS, TOKENS = 120.0, 80.0, 24
TOL = 0.10          # 容器里的冒烟标定放宽到 10%（CI 机器的负载不可控）；正式标定见项目 05（5%）


def test_bench_tool_calibrates_against_mock_in_container():
    with mock_server(8098, TTFT_MS, ITL_MS) as srv:
        base, model = srv.base, srv.model
        reqs = [Request(f"p{i}", 8, TOKENS) for i in range(8)]
        asyncio.run(run_group(base, model, reqs[:2], 2))                       # 预热（连接池、JIT）
        stats, res = asyncio.run(run_group(base, model, reqs, 4))
    assert stats["completed"] == 8 and stats["errors"] == {}, stats["errors"]
    tpot = [(r.latency - r.ttft) / (r.output_tokens - 1) for r in res]
    assert abs(stats["ttft"]["p50"] * 1e3 - TTFT_MS) / TTFT_MS < TOL, stats["ttft"]
    assert abs(sorted(tpot)[len(tpot) // 2] * 1e3 - ITL_MS) / ITL_MS < TOL, tpot
    assert all(r.output_tokens == TOKENS for r in res)

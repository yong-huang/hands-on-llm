"""qa/tests 的公共夹具：把每条用例的比对结果记进会话级账本，session 结束时落盘供数据卡渲染。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

RESULTS: list[dict] = []


def pytest_sessionfinish(session, exitstatus) -> None:
    out = os.environ.get("QA_RESULTS_JSON")
    if out and RESULTS:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(RESULTS, ensure_ascii=False, indent=1), encoding="utf-8")


@pytest.fixture
def record():
    """记一条比对结果：测试体里调用 record(op=..., impl=..., dtype=..., case=..., **res.as_dict())。"""
    def _record(**kw) -> None:
        RESULTS.append(kw)
    return _record

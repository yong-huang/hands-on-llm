"""无卡也跑的基准工具用例：TPOT 口径（去掉首 token）、汇总统计、请求体、prompt 长度控制。只依赖 numpy。"""
from __future__ import annotations

import math

import pytest

from framework.bench import Request, RequestResult, _body, _pct, _stat, aggregate, build_prompt

pytestmark = pytest.mark.nocard


def _res(ttft, latency, tokens, **kw) -> RequestResult:
    kw.setdefault("itls", [])
    return RequestResult(t0=0.0, ttft=ttft, latency=latency, output_tokens=tokens, **kw)


def test_tpot_excludes_first_token():
    """TPOT = (E2E − TTFT) / (输出 token 数 − 1)：首 token 的时间记在 TTFT 里，不重复算。"""
    a = aggregate([_res(0.2, 1.0, 9)], 1.0)
    assert a["tpot"]["p50"] == pytest.approx(0.1)


def test_tpot_undefined_for_single_token_output():
    a = aggregate([_res(0.05, 0.05, 1)], 1.0)                         # 只吐了 1 个 token：没有"每输出 token"可言
    assert math.isnan(a["tpot"]["p50"]) and a["completed"] == 1 and a["output_tokens_sum"] == 1


def test_failed_requests_are_excluded_and_counted():
    ok = _res(0.1, 0.5, 5)
    bad = RequestResult(t0=0.0, status=500, error="Internal Server Error")
    dropped = RequestResult(t0=0.0, status=-1, error="ReadTimeout")          # 网络层异常：status=-1
    a = aggregate([ok, bad, dropped], 1.0)
    assert a["completed"] == 1 and a["total"] == 3
    assert a["errors"] == {"HTTP 500: Internal Server Error": 1, "异常 ReadTimeout": 1}
    assert a["request_throughput"] == pytest.approx(1.0) and a["output_throughput"] == pytest.approx(5.0)


def test_finished_by_length_counts_only_length_stops():
    a = aggregate([_res(0.1, 0.5, 5, finish_reason="length"), _res(0.1, 0.5, 2, finish_reason="stop")], 1.0)
    assert a["finished_by_length"] == 1 and a["output_tokens_mean"] == pytest.approx(3.5)


def test_percentiles_and_itl_pooling():
    res = [_res(0.1, 0.1 + 0.1 * i, i + 1, itls=[0.1] * i) for i in range(1, 5)]   # 4 个请求，TPOT 都是 0.1
    a = aggregate(res, 2.0)
    assert a["tpot"]["mean"] == pytest.approx(0.1) and a["tpot"]["p90"] == pytest.approx(0.1)
    assert len([x for r in res for x in r.itls]) == 10 and a["itl"]["p50"] == pytest.approx(0.1)
    assert a["e2e"]["p50"] == pytest.approx(0.35) and a["output_throughput"] == pytest.approx(14 / 2)   # 0.2/0.3/0.4/0.5 的中位数


def test_stat_without_samples_is_nan():
    assert all(math.isnan(v) for v in _stat([]).values()) and math.isnan(_pct([], 50))


def test_body_for_completion_and_chat():
    req = Request("你好", 2, 8, metadata={"mock_ttft_ms": 5.0})
    b = _body("m", req, stream=True, body_extra={"top_k": 1})
    assert b["prompt"] == "你好" and b["max_tokens"] == 8 and b["stream"] is True and b["top_k"] == 1
    assert b["temperature"] == 0 and b["mock_ttft_ms"] == 5.0            # 贪心解码；extra 字段原样透传
    assert _body("m", req, stream=True, body_extra={"temperature": 0.7})["temperature"] == 0.7   # extra 可以盖掉默认值
    chat = _body("m", Request("你好", 2, 8, kind="chat"), stream=False, body_extra={})
    assert chat["messages"] == [{"role": "user", "content": "你好"}] and chat["chat_template_kwargs"] == {"enable_thinking": False}


class _Tok:
    """假分词器：一个字符一个 token。"""
    class _Out:
        def __init__(self, ids):
            self.input_ids = ids
    def __call__(self, text: str):
        return self._Out(list(range(len(text))))


@pytest.mark.parametrize("isl", [80, 200, 257])
def test_build_prompt_hits_exact_isl(isl):
    prompt, n = build_prompt(_Tok(), isl, 12345, "填充文本")
    assert n == len(prompt) == isl
    assert prompt.startswith("资料编号：12345。") and prompt.rstrip("\n").endswith(str(20))   # 唯一编号在头，数数列表在尾


def test_build_prompt_nonce_makes_prefix_unique():
    a, b = build_prompt(_Tok(), 200, 1, "填充文本")[0], build_prompt(_Tok(), 200, 2, "填充文本")[0]
    assert a != b and a[:9] != b[:9]                                       # 前 9 个字符内就不同：前缀缓存没法整段命中

// gateway 01 · 网关附加延迟测量
//
// 同一条 max_tokens=1 的短请求分别直连上游与经网关，各 30 并发 × 100 请求；
// 两条 p50 的差值即网关附加延迟（上游排队两侧同担，差值近似只剩网关开销）。
//
// 用法：k6 run -e TARGET=http://127.0.0.1:11434 -e MODEL=qwen3:4b k6_overhead.js
import http from 'k6/http';

export const options = {
    // VUS/ITERS 由外部注入：串行口径 VUS=1 ITERS=200 测附加延迟，
    // 并发口径 VUS=30 ITERS=100 记录吞吐背景
    vus: Number(__ENV.VUS || 1),
    iterations: Number(__ENV.ITERS || 200),
    // k6 v2 默认只给 p(90)/p(95)——显式声明要 med（即 p50）与 p(90)
    summaryTrendStats: ['med', 'p(90)', 'p(95)'],
};

const TARGET = __ENV.TARGET || 'http://127.0.0.1:11434';
const MODEL = __ENV.MODEL || 'qwen3:4b';

export default function () {
    http.post(`${TARGET}/v1/chat/completions`, JSON.stringify({
        model: MODEL,
        messages: [{ role: 'user', content: 'hi' }],
        max_tokens: 1,
        temperature: 0,
        stream: false,
    }), { headers: { 'Content-Type': 'application/json' } });
}

// 一行 JSON 摘要交给 shell 解析；返回空对象关掉默认文本摘要
export function handleSummary(data) {
    const d = data.metrics.http_req_duration.values;
    // k6 v2 的 counter 指标取数路径：metrics.<name>.values.count
    const reqs = data.metrics.iterations.values.count;
    const fail = data.metrics.http_req_failed ? data.metrics.http_req_failed.values.rate : 0;
    console.log(`K6SUM p50_ms=${d['med'].toFixed(2)} p90_ms=${d['p(90)'].toFixed(2)} reqs=${reqs} fail_rate=${fail}`);
    return {};
}

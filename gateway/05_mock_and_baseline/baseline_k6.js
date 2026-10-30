// gateway 05 · 基线测量：固定应答的 mock 上游，直连 vs 经网关
// 30 VU × 100 请求 × 3 轮（取中位）——mock 应答近零耗时，p50 差即干净的网关开销
import http from 'k6/http';

export const options = {
    vus: 30,
    iterations: 100,
    summaryTrendStats: ['med', 'p(90)', 'p(99)'],
};

const TARGET = __ENV.TARGET || 'http://127.0.0.1:8090';
const MODEL = __ENV.MODEL || 'mock-model';
const API_KEY = __ENV.API_KEY || '';

export default function () {
    http.post(`${TARGET}/v1/chat/completions`, JSON.stringify({
        model: MODEL,
        messages: [{ role: 'user', content: 'hi' }],
        max_tokens: 8,
        temperature: 0,
    }), {
        headers: {
            'Content-Type': 'application/json',
            ...(API_KEY ? { Authorization: `Bearer ${API_KEY}` } : {}),
        },
    });
}

export function handleSummary(data) {
    const d = data.metrics.http_req_duration.values;
    const rate = data.metrics.iterations.values.rate;
    const fail = data.metrics.http_req_failed ? data.metrics.http_req_failed.values.rate : 0;
    console.log(`K6SUM p50_ms=${d['med'].toFixed(2)} p90_ms=${d['p(90)'].toFixed(2)} p99_ms=${d['p(99)'].toFixed(2)} rate_rps=${rate.toFixed(1)} fail_rate=${fail}`);
    return {};
}

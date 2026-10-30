# gateway 02 · 三供应商协议翻译验收卡（统一 schema · finish 对齐 · 错误归一化）

- 网关：http://127.0.0.1:8000（minigw 0.2.0，三条路由）+ 故障网关 http://127.0.0.1:8002
- 上游：ollama :11434（qwen3:4b 思考）· llama-server :8081（Instruct GGUF）· mlx_lm.server :8082（Instruct 4bit）
- 时间：2026-10-31 01:15:58

## 验收 ①：三供应商 × 10 条中英请求 → 统一 OpenAI schema（pydantic 全过）

- ✅ ollama(qwen3:4b 思考): 10/10 schema+非空（10/10 过）
- ✅ llama.cpp(Instruct GGUF): 10/10 schema+非空（10/10 过）
- ✅ mlx(Instruct 4bit): 10/10 schema+非空（10/10 过）
- ✅ 三供应商 finish_reason = {'ollama(qwen3:4b 思考)': 'stop', 'llama.cpp(Instruct GGUF)': 'stop', 'mlx(Instruct 4bit)': 'stop'}
- ✅ 未知模型 → 404 model_not_found（默认路由 ollama 404 归一化）
- ✅ 错误端口 → 502 upstream_connect_error
- ✅ 半截流 → 502 upstream_truncated
- ✅ ollama(qwen3:4b 思考): 流式 1242 事件拼接一致（2107 字符）
- ✅ llama.cpp(Instruct GGUF): 流式 30 事件拼接一致（46 字符）
- ✅ mlx(Instruct 4bit): 流式 29 事件拼接一致（43 字符）

## 验收 ②：同一 prompt（temp=0 / max_tokens=2048）三供应商 finish_reason 全为 stop

（明细见上方 ② 行的输出字典；思考模型靠预算跑完思考后自然 stop）

## 验收 ③：三种上游故障 → 统一 error 信封 + 状态映射

- 未知模型 → 404 model_not_found；错误端口 → 502 upstream_connect_error；半截流 → 502 upstream_truncated

## 验收 ④（附加）：每供应商 流式拼接 == 非流式（temp=0）

（明细见上方 ④ 行；ollama NDJSON / llama.cpp SSE / mlx SSE+keepalive 三种上游流式
形态都被翻译成统一 OpenAI chunk 流）

## 结论

✅ 断言 ①②③ 全部通过（含附加 ④）

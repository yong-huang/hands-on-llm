# minivll · 自研推理引擎使用手册

minivll 是 engine 线 15 个实验共同生长出来的推理引擎包（`engine/minivll/`），
从手写 Qwen3 前向一路长到 OpenAI 兼容服务。它**不是 pip 安装的包**：就是一堆
源码模块，靠 `PYTHONPATH` 让 `python -m` 直接跑。计算只依赖 torch/numpy，
禁止 import transformers——「标准答案」只出现在各实验的对照脚本里。

三种跑法，按需选：

| 跑法 | 一句话 | 入口 |
|---|---|---|
| CLI 对话 | 不起网络，stdout 直接打印回复 | `python -m minivll.generate_cli` |
| API 服务 | 任何 OpenAI 客户端改个 base_url 就能调 | `python -m minivll.api_server` |
| 验收脚本 | 一键拉起服务 → 四项断言 → 报告落盘 → 服务退出 | `engine/15_async_api/async_api.sh` |

## 模块地图

每个模块由哪个实验长出来、负责什么（细节见各实验目录的 README 与 `.sh`）：

| 模块 | 来源实验 | 职责 |
|---|---|---|
| `weights` | 01 | safetensors 只读解析 + 权重对账 |
| `tokenizer` | 02 | byte-level BPE 教学实现 + `QwenTokenizer` 薄封装（含 chat 模板） |
| `layers` | 03 | RMSNorm / RoPE / SwiGLU（fp32 纪律） |
| `attention` | 04 | GQA 注意力（QK-Norm + RoPE + causal + KV 拼接） |
| `model` | 05 | 28 层组装 + `load_model` / `generate` 贪心循环 |
| `sampler` | 06 | 采样链（penalty→temp→top-k→top-p→min-p） |
| `cache` | 07 | KVCache v1（逐层追加，约 112 KB/token） |
| `generate` | 07 | 带计时路的生成（TTFT/TPOT，另有无缓存对照） |
| `prefix_cache` | 08 | 前缀 KV 复用（token 级精确匹配） |
| `flash_attn` | 09 | 分块 attention 教学版（online softmax） |
| `quantize` | 10 | RTN 量化（int8 per-channel / int4 group-128） |
| `block_manager` | 11-12 | 分页 KV + 引用计数 + fork 零拷贝 + CoW |
| `scheduler` | 13 | 连续批处理（FCFS 准入 + 水位抢占 + recompute） |
| `model_runner` | 14 | varlen 批前向（B 序列一次 forward） |
| `async_engine` | 15 | 异步引擎：submit → asyncio.Queue 逐 token 推流 |
| `api_server` | 15 | OpenAI 兼容服务（`/v1/chat/completions` + SSE） |

## 环境准备

**Python 环境**：全系列统一用 `~/venvs/llmlab`（Python 3.12，uv 创建）。
不需要手动建——任何实验的 `.sh` 都会 source `scripts/load_resources.sh`，
环境不存在时懒创建、缺包时补装。手動补装服务端三件套：

```bash
uv pip install --python ~/venvs/llmlab/bin/python fastapi uvicorn openai
```

**模型权重**：默认找 `~/models/Qwen3-0.6B`（约 1.4GB）。已下载则秒级跳过，
没有就用 ModelScope（国内直连快的模型托管平台）拉下来：

```bash
source scripts/load_resources.sh
ensure_modelscope_model "Qwen/Qwen3-0.6B"    # 下载到 ~/models/Qwen3-0.6B
```

## 跑法一：CLI 对话（实验 05 入口）

```bash
cd engine && PYTHONPATH=. ~/venvs/llmlab/bin/python -m minivll.generate_cli \
    --prompt "用一句话介绍量子纠缠"
```

stdout 只输出模型回复文本（chat 模板已关闭思考模式，贪心解码，确定性可复现）。

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model` | `~/models/Qwen3-0.6B` | 权重目录（config.json + safetensors） |
| `--prompt` | `你好` | 用户输入 |
| `--max-new-tokens` | 100 | 最多生成多少个 token |
| `--device` | 自动 | MPS 可用则 `mps`，否则 `cpu`；可显式传 |

`PYTHONPATH=.`（即 `engine/` 目录）是关键——包没装进 venv，导入全靠它。
以下所有命令同理，不再重复。

## 跑法二：OpenAI 兼容 API 服务（实验 15 入口）

起服务（长驻）：

```bash
cd engine && PYTHONPATH=. ~/venvs/llmlab/bin/python -m minivll.api_server \
    --model ~/models/Qwen3-0.6B --port 8321
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model` | `~/models/Qwen3-0.6B` | 权重目录；API 里的 model id = 目录名 |
| `--host` | `127.0.0.1` | 监听地址 |
| `--port` | `8000` | 监听端口（实验脚本用 8321，避免与 gateway 线撞车） |

首次启动要加载权重进 MPS，等 `/health` 返回 ok 再发请求（脚本最多等 120 秒）。

三个端点：

| 端点 | 用途 |
|---|---|
| `GET /health` | 就绪探针，返回 `{"ok": true, "running": <批内请求数>}` |
| `GET /v1/models` | OpenAI 兼容模型列表 |
| `POST /v1/chat/completions` | 对话补全；`"stream": true` 走 SSE |

**非流式**（一次拿全文）：

```bash
curl http://127.0.0.1:8321/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

**流式**（SSE——Server-Sent Events，服务器把响应拆成一条条 `data:` 消息单向推给客户端）：

```bash
curl -N http://127.0.0.1:8321/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":64,"stream":true}'
```

**openai SDK**（零改造接入，`api_key` 服务端不校验、占位即可）：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8321/v1", api_key="minivll")
stream = client.chat.completions.create(
    model="Qwen3-0.6B",                      # /v1/models 返回的 id（权重目录名）
    messages=[{"role": "user", "content": "你好"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

任何 OpenAI 兼容客户端（LangChain、Dify、curl 脚本……）同理，改 base_url 即可。

## 跑法三：一键验收脚本

```bash
cd engine/15_async_api
./async_api.sh            # 默认 all：apply + observe
./async_api.sh apply      # 拉起服务 → 四项断言 → 报告落盘 → 服务退出
./async_api.sh observe    # 拉起服务 + 单条非流式冒烟
./async_api.sh clean      # 删除验收报告
```

apply 的完整闭环：确保权重就位（没有则自动 ModelScope 下载）→ 清理端口上
**残留的旧版 minivll 服务**（只清自己的进程；端口被别的程序占用则报错退出，
防止请求打到旧实现——health 照样 ok 但验收全 ❌ 的坑）→ 后台起服务并轮询
就绪 → 跑四项断言（SDK 4 路并发流式 / SSE 裸协议 / 流式拼接与非流式逐字符
一致 / 并发收益 ≥1.3×）→ 报告写 `results/engine_15_api_card.md` → trap 兜底杀服务。

## Python API：把引擎当库用

**同步生成**（实验 05-07 的接口，适合脚本与验收）：

```python
from minivll.model import load_model, generate
from minivll.tokenizer import QwenTokenizer

tok = QwenTokenizer("~/models/Qwen3-0.6B")
model, cfg = load_model("~/models/Qwen3-0.6B")          # bf16 + 自动 MPS
ids = generate(model, tok, prompt="你好", max_new_tokens=100,
               enable_thinking=False)                   # 传 sampler= 则走实验06采样链
print(tok.decode(ids))
```

要 TTFT/TPOT 计时，用 `minivll.generate.generate_cached`——返回 `GenStats`，
带 `ttft_s`、`tpot_ms`、`tok_per_s`、`stopped_on`（eos / max_tokens）。

**异步引擎**（实验 15 的接口，适合自己搭服务）：

```python
import asyncio
from minivll.model import load_model
from minivll.async_engine import AsyncEngine
from minivll.tokenizer import QwenTokenizer

async def main():
    tok = QwenTokenizer("~/models/Qwen3-0.6B")
    model, _ = load_model("~/models/Qwen3-0.6B")
    engine = AsyncEngine(model, max_batch=8)
    await engine.start()
    gen = await engine.submit(tok.encode("你好"), max_new=32)   # 注意：收 token ids
    while (item := await gen.queue.get()) is not None:          # None = 生成结束
        print(item, end=" ")
    print("\nstop_reason:", gen.stop_reason)
    await engine.stop()

asyncio.run(main())
```

`submit` 收的是**编码后的 token ids**（要不要套 chat 模板由调用方决定——
api_server 里是 `tok.encode(tok.build_chat_text(messages, ...))`）。

## 诚实边界与已知坑

- **采样固定贪心**：API 的 `temperature`/`top_p` 被接受但忽略——确定性让
  「流式拼接 == 非流式输出」的验收断言能严格成立。要采样，走 Python API
  传实验 06 的 `Sampler`；服务化接入属后续工程。
- **无鉴权、单进程**：教学定位。生产部署（鉴权、多 worker、优雅重启）
  用 inference 线的 llama-server / vLLM。
- **MPS 前向是阻塞调用**：engine loop 每次 forward 后 `await asyncio.sleep(0)`
  让出事件循环，HTTP 的接受与 SSE 推送发生在两次 forward 之间——本实验的
  并发规模（≤8 并发）内够用。
- **SSE 增量是「稳定前缀差」**：byte-level BPE 可能把一个多字节字符拆在
  相邻 token 里，全量解码的中间态末尾会出现替换符。服务端 hold 住最后一个
  未定型 token，只发字节完整的前缀，收尾 flush 余下部分——客户端不要自己
  按 token 切分。
- **停止符**：`<|im_end|>`（151645）与 `<|endoftext|>`（151643）；
  `min_new_tokens > 0` 时先禁用停止符再选 token（HF 同款机制）。

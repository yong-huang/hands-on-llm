"""minivll —— engine 线 20 个实验共同生长的自研推理引擎。

目标形态见 docs/llm_engine_dev.md 的终极蓝图：从手写 Qwen3 前向（实验 01-05），
到采样与 KV cache（06-10）、内存与调度直至 OpenAI 兼容服务（11-15）、
投机解码与过压测收官（16-20）。本包只依赖 torch/numpy，
禁止 import transformers 做计算——「标准答案」只出现在实验的对照脚本里。

模块按实验逐个长出来：
    weights    实验01  safetensors 只读解析 + 权重对账（加载器的地基）
    tokenizer  实验02  byte-level BPE 教学实现 + QwenTokenizer 薄封装
    layers     实验03  RMSNorm / RoPE / SwiGLU（fp32 纪律 + prefill/decode 双路径）
    attention  实验04  GQA 注意力（朴素全矩阵，QK-Norm+RoPE+causal+KV 拼接）
    model      实验05  Qwen3ForCausalLM 手写版（28 层组装 + generate 贪心循环）
    generate_cli 实验05 python -m 入口：chat 模板 + 贪心解码的对话 CLI
    sampler    实验06  采样链（penalty→temp→top-k→top-p→min-p）+ 可复现抽签
    cache      实验07  KVCache v1（逐层追加，112 KB/token）
    generate   实验07  生成循环（TTFT/TPOT 计时 + 无缓存对照路）
    prefix_cache 实验08 前缀 KV 复用（token 级精确匹配 + 公共前缀收敛）
    flash_attn  实验09  分块 attention 教学版（online softmax，线性峰值内存）
    quantize    实验10  RTN 量化（int8 per-channel / int4 group-128 + 导出加载）
    block_manager 实验11 BlockManager + PagedKVCache（分页 KV，同 KVCache 接口）
                实验12 v2：引用计数 + fork 零拷贝共享 + CoW
    scheduler   实验13  连续批处理调度器（FCFS 准入 + 水位抢占 + recompute）
    model_runner 实验14 varlen 批前向（B 序列一次 forward，块对角掩码）
    async_engine 实验15 异步引擎（submit → asyncio.Queue 逐 token 推流，接 13/14 批调度）
    api_server  实验15  OpenAI 兼容服务（/v1/chat/completions，SSE hold-one-token 稳定前缀）
"""

__version__ = "0.1.0"

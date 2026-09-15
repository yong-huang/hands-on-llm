# 双框架服务对比卡（生成于 2026-09-15 10:30:32）

- 同一套实验（同前缀 cache 四连问 + 4 路并发连发）分别打两个 OpenAI 兼容服务
- MLX=社区 4bit，llama.cpp=Q4_K_M；速度绝对值受运行时影响，重点看相对行为

## 指标对照

| 指标 | MLX server | llama-server |
|---|---|---|
| cache 命中（Q1→Q4 TTFT） | 222 → 141 → 131 → 141 ms | 134 → 62 → 61 → 60 ms |
| 4 路并发 | 墙钟 2.3s（TTFT: 556, 555, 554, 554 ms） | 墙钟 3.6s（TTFT: 93, 897, 1997, 91 ms） |

## 选型结论
- **日常自用（Python 生态、脚本内嵌）**：mlx_lm 一行加载即可；mlx_lm.server 适合快速给本地工具挂个端点
- **给 Agent / 多客户端**：llama-server——slot 级 prompt cache、-np 并发、--cache-reuse 都是现成的
- cache 实验收看 TTFT 是否从 Q1 的全价断崖下降：llama-server 命中显著；
  mlx_lm.server 的行为以本卡实测为准（它是面向单用户的简单服务器）
- 并发实验收看墙钟与各请求 TTFT：排队会推高后发请求的 TTFT，这就是实验 10 要量化的「并发甜点」
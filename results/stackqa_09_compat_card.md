# stackqa 09 · 模型 × 引擎 × 精度 兼容性矩阵

- 机器：arm64，macOS 27.2；MLX 0.32.2，mlx-lm 0.31.3，torch 2.14.0；llama-server（llama.cpp）；minivll（engine 线自研引擎）；耗时 15.8 分钟；生成时间 2026-12-02 20:10:45
- 判据：一致率 < 90% 或答题正确率比基准格低 > 15% 判 FAIL；架构不在引擎的权重映射表里判 UNSUPPORTED；缺权重判 BLOCKED

## 一、矩阵热力表

| 模型 · 精度 | mlx | llama | minivll |
|:---|:---|:---|:---|
| Qwen3 · bf16 | ✅ PASS<br>答题 50% | ✅ PASS<br>答题 55%（跨引擎不比一致率） | ✅ PASS<br>答题 55%（跨引擎不比一致率） |
| Qwen3 · 8bit | ✅ PASS<br>一致 100% · 答题 50% | ✅ PASS<br>答题 60%（跨引擎不比一致率） | — |
| Qwen3 · 4bit | ✅ PASS<br>一致 100% · 答题 50% | ✅ PASS<br>答题 50%（跨引擎不比一致率） | — |
| Qwen3 · int8 | — | — | ✅ PASS<br>答题 60%（跨引擎不比一致率） |
| Qwen3 · int4 | — | — | ❌ FAIL（smoke） |
| Qwen3 · 5bit | — | ❌ FAIL（consistency）<br>一致 59% · 答题 85% | — |
| GLM-4 · 4bit | ✅ PASS<br>答题 50% | — | ⛔ UNSUPPORTED（load） |
| DeepSeek · 4bit | ✅ PASS<br>答题 50% | ❌ FAIL（needle）<br>答题 50% | ⛔ UNSUPPORTED（load） |

## 二、逐格明细

| 格 | 引擎 | 精度 | 加载 (s) | 一致率 | 答题 | 大海捞针 | TTFT p50 (ms) | TPOT p50 (ms) | 输出 (tok/s) | 结论 / 原因 |
|:---|:---|:---|---:|---:|---:|:---:|---:|---:|---:|:---|
| q06-mlx-bf16 | mlx | bf16 | 2.1 | nan% | 50% | ✅ | 528 | 7.3 | 259 | ✅ PASS  |
| q06-mlx-8bit | mlx | 8bit | 2.4 | 100% | 50% | ✅ | 545 | 7.4 | 252 | ✅ PASS  |
| q06-mlx-4bit | mlx | 4bit | 2.1 | 100% | 50% | ✅ | 517 | 6.6 | 238 | ✅ PASS  |
| q06-mv-bf16 | minivll | bf16 | 2.5 | 14% | 55% | ✅ | 201 | 56.9 | 55 | ✅ PASS  |
| q06-mv-int8 | minivll | int8 | 3.6 | 14% | 60% | ✅ | 238 | 50.7 | 53 | ✅ PASS  |
| q06-mv-int4 | minivll | int4 | 3.1 | nan% | nan% | — | nan | nan | nan | ❌ FAIL（smoke） 复读（「中国有首都，但不是首都。」重复 8 次） |
| q06-llama-bf16 | llama | bf16 | 1.5 | 14% | 55% | ✅ | 287 | 19.7 | 162 | ✅ PASS  |
| q06-llama-8bit | llama | 8bit | 1.0 | 14% | 60% | ✅ | 279 | 14.6 | 206 | ✅ PASS  |
| q06-llama-4bit | llama | 4bit | 1.0 | 7% | 50% | ✅ | 283 | 13.3 | 225 | ✅ PASS  |
| q4b-llama-q8 | llama | 8bit | 2.5 | nan% | 85% | ✅ | 1544 | 43.2 | 58 | ✅ PASS  |
| q4b-llama-q5 | llama | 5bit | 2.0 | 59% | 85% | ✅ | 1656 | 50.1 | 50 | ❌ FAIL（consistency） 与基准格 q4b-llama-q8 的一致率 59% |
| q4b-llama-q4 | llama | 4bit | 2.0 | 21% | 90% | ✅ | 1582 | 44.5 | 58 | ❌ FAIL（consistency） 与基准格 q4b-llama-q8 的一致率 21% |
| q4b-mlx-4bit | mlx | 4bit | 2.1 | 3% | 50% | ✅ | 511 | 7.2 | 265 | ✅ PASS  |
| q4b-mv-bf16 | minivll | bf16 | 5.1 | 34% | 95% | ✅ | 584 | 112.4 | 18 | ✅ PASS  |
| q17-mlx-4bit | mlx | 4bit | 2.6 | nan% | 50% | ✅ | 484 | 7.0 | 275 | ✅ PASS  |
| glm-mlx-4bit | mlx | 4bit | 2.5 | nan% | 50% | ✅ | 468 | 6.7 | 286 | ✅ PASS  |
| glm-mv-4bit | minivll | 4bit | nan | nan% | nan% | — | nan | nan | nan | ⛔ UNSUPPORTED（load） 架构 glm4 不在 minivll 的权重映射表里（加载阶段即报错） |
| ds15-mlx-4bit | mlx | 4bit | 1.5 | nan% | 50% | ✅ | 459 | 6.6 | 292 | ✅ PASS  |
| ds15-mv-4bit | minivll | 4bit | nan | nan% | nan% | — | nan | nan | nan | ⛔ UNSUPPORTED（load） 架构 qwen2 不在 minivll 的权重映射表里（加载阶段即报错） |
| ds7-mlx-4bit | mlx | 4bit | 2.3 | nan% | 50% | ✅ | 467 | 6.7 | 286 | ✅ PASS  |
| ds7-llama-q4 | llama | 4bit | 2.1 | nan% | 50% | ❌ | 3626 | 89.4 | 27 | ❌ FAIL（needle） 8K 大海捞针没找回秘钥 |

覆盖：21 格，3 个模型家族（DeepSeek / GLM-4 / Qwen3），3 种引擎；结论分布 PASS 15，FAIL 4，BLOCKED 0，UNSUPPORTED 2。

## 三、新模型接入验证清单

1. 权重能加载：目录结构与 config.json 可读，权重格式与引擎匹配（HF safetensors / MLX / GGUF）
2. 架构被引擎识别：model_type 与算子映射表对得上，不认识的权重名要在加载阶段就报错，不能带病运行
3. 冒烟输出正常：不为空、不复读、不出现替换字符
4. 与基准实现的一致率：固定 prompt 集贪心续写，逐字符或逐 token 比对
5. 答题正确率：有标准答案的小题集，与基准格的差距在阈值内
6. 长上下文：8K 大海捞针能找回秘钥
7. 性能基线：TTFT / TPOT / 吞吐记录在案，作为后续回归的基线
8. 错误路径：缺权重、坏路径、不支持的精度，都要给出可读的原因而不是挂死

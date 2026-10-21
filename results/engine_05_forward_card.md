# engine 05 · 完整前向对照报告（手写 Qwen3ForCausalLM vs HF，bf16）

- 设备 mps · dtype bfloat16 · prompt「你好，用一句话介绍你自己。」· 贪心解码
- HF 侧：attn_implementation=eager（与手写同算式，实验 04 结论）；两侧共用 minivll 的 QwenTokenizer（排除分词差异）

## 验收 ②a：logits 对照（bf16）

- 全序列 19 个位置 × 词表 151,936：max_abs_diff = 0.000e+00（阈值 0.001），✅
- 末位置 argmax：✅ 两侧同 token（104198）
- 模型加载：手写 0.2s（fp32/bf16 权重从 safetensors 直读）

## 验收 ②b：greedy 生成 token 序列一致（双侧同款贪心循环，禁 eos 强制 100 token）

- 说明：不用 HF 的 generate()（其处理器链含采样参数与停止时机差异，属「生成策略」而非「模型前向」）；两侧用同一套贪心循环机制对照
- 自然停止：手写 12 token（0.4s）——回答「我是AI助手，致力于帮助您解决问题和获取信息。」
- 强制 100：手写 2.8s（35.9 tok/s）vs HF eager 1.5s（67.2 tok/s）
- 前 100 个 token：✅ 逐位一致；长度一致：✅
- 第 100 token 截断的文本尾部：「…提问！ 😊✨欢迎随时提问！ 😊✨欢迎随时提问！ 😊✨欢迎」

## 结论

✅ 全部断言通过
- 注意：HF 侧若改回 SDPA 内核，逐位一致将不成立（实验 04 Q1）；本对照的「同算式」前提是 eager。

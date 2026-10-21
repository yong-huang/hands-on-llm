# engine 13 · Continuous Batch Scheduler 报告（50 泊松请求 · 池 120 块）

- MockModel 驱动：真实 BlockManager/PagedKVCache 记账 + 确定性输出
- 压力设定：50 请求总需求约 250 块（若全部常驻），池只有 120 块——必然出现等待与抢占

## 场景

- 50 个请求：prompt 24–120 token、生成 16–48 token、泊松到达（平均间隔 20 步，跨度 995 步）
- 块池 120 块（1920 token 槽位）；全并发总需求约 343 块——产能缺口的抢占与等待不可避免

## 验收 ①：50 请求全部完成（无死锁 · 防饿死 · 压力真实）

| 指标 | 实测 | 判定 |
|:---|:---|:---:|
| 完成请求 | 50 / 50 | ✅ |
| 调度步数 | 887 | （上限 5000，无死锁） |
| 最长等待 | 111 步 | 阈值 ≤800，✅ |
| 抢占次数 | 1666（涉及 42 个请求） | ✅ 压力真实 |
| 墙钟耗时 | 1.4 s | 模拟步，非模型耗时 |

- 抢占语义：押后最年轻 running，释放其块、丢弃已生成 token，回 waiting 等待整段重算（recompute）——最老优先准入保证其等待有界

## 验收 ②：并发度时间线

- 时间线 887 步：running 峰值 9、均值 6.7、waiting 峰值 46
- 图已落盘：`/Users/hyhit/Desktop/workspace/projects/hands-on-llm/results/engine_13_timeline.png`（下图内嵌）

![并发度时间线](engine_13_timeline.png)

（时间线图已生成）
## 结论

✅ 全部断言通过
- 调度器与模型解耦（forward 接口），实验 15 的 AsyncEngine 将把本调度器接到真模型与 API 服务之间。

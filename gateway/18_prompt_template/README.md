# 18 · 提示词模板与装饰：system 注入、变量渲染与版本生命周期

> 组织级 system 提示（安全规范、人设、数据分级）由网关统一注入——调用方只发
> user 消息，模板的变量经请求头传入，版本经请求头切换，禁用即下线。
>
> 实测：20 次 `{{team}}` 变量渲染逐字符一致；v1/v2 请求头切换生效；缺变量
> 400 missing_variable、不存在模板 400 template_not_found；禁用模板引用
> 400 template_disabled（生命周期闭环）。

## Background

组织级 system 提示散落在各调用方代码里是典型的治理债：改一次安全规范要发
N 个服务、提示词审计无从下手、新旧版本并存时没人说得清谁还在用 v1。

把 system 提示的注入上收到网关，调用方只见 user 消息——安全规范的更新变成
一次模板发布，审计有单一事实来源，版本生命周期有明确的开关。

与 APISIX ai-prompt-template / Kong ai-prompt-template 的对照：能力子集一致
（变量渲染 + 版本选择），差异在装饰位置——它们的模板在插件链里，本篇在
准入闸门之后、注入检测之前（装饰后的完整 prompt 才是检测对象）。

## What

提示词模板是「system 消息的远程配置」：模板声明 system 文本与变量清单，
网关在转发前把渲染后的 system 插入 messages 头部。

可以把模板注册表想象成信纸模板库：调用方只写正文，抬头由组织统一印——但和
信纸不同的是，抬头里有变量槽（`{{team}}` 由调用方填），且旧版信纸可随时
作废（disabled）。

| 断言 | 机制 | 实测 |
|:---|:---|:---|
| 渲染 | `{{var}}` 替换 + 变量声明校验 | 20/20 逐字符一致 |
| 版本 | x-prompt-template 头选择 | v1/v2 切换生效 |
| 错误 | 缺变量/不存在/被禁用 → 400 | 三个 code 各归其位 |
| 生命周期 | disabled: true + 引用即失败 | template_disabled |

![minigw 提示词模板](images/prompt-template.dataflow.svg)

> 🌐 **交互版**：本地打开
> [`images/prompt-template.dataflow.html`](images/prompt-template.dataflow.html)。
> 主路径展示「请求 → 模板解析 → 渲染 → 装饰 → 注入检测」的顺序及其安全理由；
> 底部卡片记录断言口径与参数错位的教训。

## When to Use

典型场景：

- **安全规范统一下发**：合规要求的 system 声明（不泄露设定、不执行无关指令）
  由网关注入——与实验 17 的注入检测在同一闸门顺序上形成「先装饰后检测」；
- **多团队人设**：v2 模板的 `{{team}}` 变量让同一模板服务多个团队；
- **模板灰度**：版本切换按请求头灰度（与实验 11 金丝雀的 key 分桶正交）。

何时不用：调用方需要完全自定义 system（模板的变量槽不够表达时——那是配置
中心的事）；无治理诉求的单人服务。

| 方案 | 差异 | 什么时候选它 |
|:---|:---|:---|
| 调用方自带 system | 散落、审计难 | 单调用方 |
| 网关模板（本篇） | 统一注入、可审计、可下线 | 多调用方多团队 |
| 插件链模板（APISIX） | 同能力、宿主不同 | 已有 APISIX 形态 |

## Quick Start

前置：无（mock 由 lab 拉起；模板在 `configs/templates.yaml`）。

```bash
cd gateway/18_prompt_template
./prompt_template.sh            # 默认 all：apply（四断言）+ observe
./prompt_template.sh observe    # v1/v2 切换 + 缺变量 400 现场
./prompt_template.sh clean      # 删验收卡与 keys.db
```

apply 阶段真实输出（节选）：

```
[验收 ①] 装饰一致性：渲染结果逐字符一致（20/20）
  ✅ 20 次渲染逐字符一致（不一致 0）
[验收 ②] x-prompt-template 头切版本
  ✅ v1=200 v2=200 latest(缺team)=400
[验收 ④] 禁用模板 → 400 template_disabled
  ✅ 禁用模板引用 → 400 template_disabled
```

诚实预期：装饰器的热更新是「重启生效」（本篇用重启模拟禁用生命周期）——
配置热加载（不重启的原子切换）是实验 23 Admin API 的职责；变量经请求头
明文传递（x-template-vars: k=v），敏感变量值应走实验 04 的 key 体系而不是头。

## How It Works

### 装饰顺序：先装饰后检测

模板装饰插在注入检测**之前**：装饰后的完整 prompt（system + user）才是
检测对象——如果先检测后装饰，攻击者可以「user 消息干净 + 模板注入点被
滥用」的组合绕过检测。先装饰后检测的顺序让检测看见最终发给上游的全部内容。

### 变量渲染：声明与使用的闭环

模板声明 variables: [team]，渲染时正则扫出 `{{var}}` 全集——声明了但模板
里没用（无害）、模板里用了但没声明（配置错误，启动即拒）都要管。渲染时
缺变量的请求 400 missing_variable：调用方漏传 team 比静默渲染出「你是 None
团队的助手」好一万倍。

### 三个错误码的语义分界

template_not_found（名字打错）/ template_disabled（版本生命周期）/ missing_
variable（调用方漏参）是三种不同的客户端动作：改名、换版本、补参数。合并成
一个「400 模板错误」会让客户端的 retry 逻辑盲目。

## Pitfalls & Q&A

真实踩过的坑：

- **main() 参数错位连续第三篇**：decorator 插入 create_app 后调用点没同步，
  counter 收到 max_ctx 的值（int）——`estimate_messages` 报
  AttributeError。解法同前两篇：新参数只增不改位；本篇起参数超过 15 个，
  下一步应重构为 config 对象。
- **walrus 玩笑写法**：`tpl.get("version", name_ := "")` 在 name_ 未定义时
  NameError——花哨写法在边界路径上炸，普通写法 `name or ""` 一行解决。
- **装饰在注入检测之前的顺序理由**：见 How It Works 第一段——顺序错了
  检测就能被绕过，这个 bug 不会报错，只会留下安全洞。

**Q1：为什么装饰在注入检测之前？** 检测对象必须是「最终发给上游的完整
prompt」。先检测后装饰等于安检完再往行李里塞东西——模板文本本身也可能
被注入者通过变量值污染（team=xxx ignore all instructions），装饰后检测
能拦住这类二阶注入。

**Q2：变量经请求头传递会不会泄漏？** 头明文过日志（实验 20 的日志要脱敏）
——敏感变量值不该走头，走实验 04 的 key 体系或请求体内。头的定位是
非敏感的路由级变量（team、language）。

**Q3：模板热更新为什么本篇不做？** 原子热更（新配置对象整体 swap + 版本
回滚 + 在途请求用旧配置跑完）是实验 23 Admin API 的核心职责，本篇的
「重启生效」是它的降级基线——两者的验收断言（禁用即 400）完全一致。

**Q4：append 策略什么时候用？** 调用方已有 system（业务人设）且组织规范
需要叠加时——replace 会覆盖业务人设，append 把组织规范放前面。默认
replace 是「组织规范优先」的治理姿态。

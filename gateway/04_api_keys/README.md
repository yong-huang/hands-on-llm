# 04 · 虚拟 API Key 与鉴权：认证、授权、轮换与哈希落库

> 本篇给 minigw 装上第一道安全闸：`gw-` 前缀的虚拟 key（虚拟 key 指由网关自己
> 签发和管理、与上游供应商无关的凭证），标准库 sqlite3 落库（写入数据库文件），
> CLI 管理全生命周期。
>
> 实测：无 key/乱 key/过期 key/被禁 key 全部 401、白名单外模型 403、轮换后旧 key
> 5 连发全 401 且新 key 继承白名单、keys.db 全量 dump（把整个数据库内容原样导出
> 成文本）中 5 把明文 key 零泄漏。

## Background

实验 03 收尾的网关是「裸奔」的：任何人拿到地址就能调任意模型。真实部署里这是
第一个要堵的洞——推理服务花钱（token）、有合规边界（哪些调用方能用哪些模型），
入口必须能回答「你是谁」和「你配吗」两个问题。

直接把上游供应商的 key 发给每个调用方是常见错误做法：key 无法按调用方粒度
吊销、换供应商要全网重发、用量无法归因。

网关自签虚拟 key 是标准解法——调用方只见 `gw-xxx`，网关负责映射到上游凭证与
配额。本篇正是这个最小闭环：虚拟 key 的生成、认证、模型级授权、轮换与禁用，
全部亲手实现。

## What

虚拟 key 是网关自签的调用凭证：一串 `gw-` 前缀的随机字节，在网关侧对应一条
记录（名称、模型白名单、过期时间、禁用位）。

可以把 keys.db 想象成小区门禁：`gw-` 卡是业主卡，白名单是你能进的楼栋，过期
时间是租约——但和门禁卡不同的是，卡号数据库里只存指纹（SHA-256，把任意长度
输入压成固定 64 位十六进制的单向函数），捡到卡的人拿不到卡号本身。

三个组件各管一段：

| 组件 | 职责 | 关键实现 |
|:---|:---|:---|
| `minigw/auth.py` | 存储 + 校验 | sqlite3 标准库；`verify()` 返回结构化判定 |
| `minigw/cli.py` | 生命周期管理 | create/list/disable/rotate 四个子命令 |
| `proxy.py` 鉴权链 | 每请求闸门 | 401 认证 → 403 白名单 → 404 准入 |

![minigw 虚拟 API Key](images/key-auth.architecture.svg)

> 🌐 **交互版**：本地打开
> [`images/key-auth.architecture.html`](images/key-auth.architecture.html)。
> 主路径是三段闸门（左→右），管理面在下方（CLI → keys.db）；底部卡片记录
> 闸门顺序的防线逻辑与首跑踩坑。

## When to Use

典型场景：

- **多调用方隔离**：CI、内部服务、个人脚本各持一把 key，泄漏时精确吊销一把；
- **模型级授权**：`mini-only` 的 key 只能调 `qwen-mini`——配额与合规按 key 划界
  （实验 13 的成本预算按 key 记账，前置就是它）；
- **凭证轮换**：定期或泄漏后换 key，旧 key 即时失效。

何时不用：单机个人玩具（谁都能碰的网关加 key 只添麻烦）；需要 OAuth（委托第三
方身份的开放授权协议）/组织级 SSO（Single Sign-On，单点登录）的场景——那是身份
提供方的活，虚拟 key 是它的下游。

| 方案 | 差异 | 什么时候选它 |
|:---|:---|:---|
| 无鉴权 | 零成本 | 单机自用 |
| 共享上游 key | 无法吊销单个调用方 | 一次性脚本 |
| 虚拟 key（本篇） | 按调用方签发/吊销/授权 | 任何多调用方形态 |

## Quick Start

前置：实验 03 的注册表与四个运行时在跑（`providers.sh start all`）。

```bash
cd gateway/04_api_keys
./key_auth.sh            # 默认 all：apply（lab 自含五断言）+ observe（CLI 演示）
./key_auth.sh clean      # 删验收卡与 keys.db
```

apply 阶段真实输出（节选）：

```
[验收 ①] 认证 / 授权矩阵
  ✅ 无 key → 401 missing
  ✅ 白名单外模型 → 403 model_forbidden
  ✅ 过期 key → 401 key_expired
[验收 ②] 轮换后旧 key 5 连发全 401
  ✅ 旧 key 5 连发 → [401, 401, 401, 401, 401]
  ✅ 新 key → 200（白名单继承）
[验收 ③] keys.db 全量 dump 无明文
  ✅ 5 把明文 key 均不在 dump 中（泄漏 0）
```

CLI 日常用法（明文只在 create/rotate 打印一次，终端历史是唯一副本）：

minigw 包在 `gateway/` 目录，命令需带 `PYTHONPATH=..`（key_auth.sh 内部即此
做法）：

```bash
PYTHONPATH=.. python -m minigw.cli --db keys.db create --name ci --models qwen-mini --days 30
PYTHONPATH=.. python -m minigw.cli --db keys.db list        # 只露哈希前 8 位
PYTHONPATH=.. python -m minigw.cli --db keys.db rotate --key gw-xxxx
```

诚实预期：lab 的 `keys.db` 每次运行重建（key 随运行失效），长驻 key 请单独建库；
验收 ① 的「白名单外模型 → 403」发生在注册表查表**之前**——一个 key 不可能通过
探测 403/404 的差异得知未授权模型是否存在。

## How It Works

### 三段闸门，顺序即防线

每个请求依次过三关：认证（401：key 缺失/未知/禁用/过期——「你是谁」）、授权
（403：模型白名单——「你配吗」）、准入（404：注册表查表——「模型存在吗」）。
顺序不可交换：401 先于 403，不存在的 key 不配知道白名单长什么样；403 先于 404，
越权的 key 不配知道模型存不存在。

### 哈希落库：为拖库而设计

`create()` 生成 `gw-` + 64 位十六进制随机数，落库前只剩 SHA-256。拖库（攻击者
把整个数据库文件偷走）拿到的只是摘要，反向算不出 key（SHA-256 单向性），鉴权时
对来路 key 做同样哈希再查表即可。

验收 ③ 把库全量 dump 后搜所有明文 key，泄漏数必须为 0——这条断言的存在本身
就是「落库无明文」设计选择的验收手段。

### 轮换：禁用 + 继承

`rotate()` = 旧 key 置 `disabled=1` 并记 `rotated_to` 指向新 key + 新 key 按旧
白名单签发。轮换是原子风险切换：验收 ② 证明旧 key 在轮换后的 5 连发里全部 401
（没有宽限期——泄漏场景下宽限期就是攻击窗口）。

### 白名单的存储与判定

白名单存 JSON 数组（`["qwen-mini"]` 或 `["*"]`），`verify()` 判定
`model in allowed or "*" in allowed`。数组而不是前缀匹配：模型名是有限枚举
（实验 03 的注册表就是清单），精确列表比模式规则好审计。

## Pitfalls & Q&A

真实踩过的坑：

- **lab 缩进把测试写进了 `with` 块外**：client 在进入断言前已关闭，每个请求都报
  `Cannot send a request, as the client has been closed`——现象在调用点，根因在
  作用域。改为显式 `c.close()` 于 finally。
- **明文 key 的生命周期只有一次打印**：`create`/`rotate` 的 stdout 是唯一副本，
  没有查询接口兜底——这是特性不是缺陷（可查询明文的存储等于没哈希）。
- **过期测试不用改系统时间**：`--days -1` 直接造出已过期的 key，`expires_at`
  是普通 unix 秒，比较发生在每次 `verify()`。

**Q1：为什么 403 的错误码是 `model_forbidden` 而不是笼统的 `forbidden`？** 错误
码是给客户端程序的契约——区分「key 无效」（换 key）与「key 无权用此模型」（换
模型或申请提权）是两种完全不同的客户端动作。

**Q2：sqlite3 单文件扛得住网关并发吗？** 本篇的写操作只有管理面（CLI），数据面
每请求两次主键（key_hash，表的唯一标识列）查询——认证、授权各一次 verify（见
Q4）。

单进程事件循环内顺序执行，连 WAL（Write-Ahead Log，sqlite 的写前日志并发机制）
都用不上。实验 24 多实例时把共享状态迁 Redis，sqlite 留给管理面。

**Q3：轮换为什么不支持「旧 key 保留 N 小时」的宽限期？** 宽限期对定期轮换友好，
对泄漏轮换致命。本篇选硬切换；要做平滑轮换，正确的做法是签发重叠期的新旧两把
key，而不是让旧 key 残留有效性。

**Q4：`verify()` 为什么拆成两次调用（认证不带模型、授权带模型）？** 401 与 403
是两个闸门，日志与指标要分开计数；合成一次调用会让「没带 key」和「带了 key 但
越权」混在一个判定里，实验 21 的错误率面板会失真。

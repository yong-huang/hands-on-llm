# 23 · Admin API 与配置热更新：不重启的运维能力

> 独立 admin token 鉴权的 CRUD 端点 + YAML 热加载原子切换——改一次配置从
> 「重启进程」变成「POST /admin/reload」。
>
> 实测：新增 key 15ms 内可用；改 models.yaml 增加部署 → 不重启 5s 内新模型
> 200；热更新期间 5193 请求零连接错误零 5xx；坏 YAML → 400 + 旧配置照常服务。

## Background

前 22 个实验的网关在启动时读一次配置，之后就是「死配置」——加一把 key 要重启、
改一个路由要重启、修一个模板还是要重启。生产环境里重启意味着在途请求中断、
流量突发打到冷启动的实例上。

配置热更新是运维能力的分水岭：改配置不重启，网关从「静态代理」升级为「可运维
服务」。而 Admin API 让这些操作可以通过 HTTP 远程执行——不需要 SSH 到机器上
改文件。

本篇交付两个能力：独立 admin token 的 CRUD 端点，以及 YAML 热加载原子切换。

## What

Admin API 是一组以 `/admin/*` 为前缀的路由（独立 token 鉴权，与业务 key 完全
分离）。热更新是 `HotReloader`：mtime 轮询 + `POST /admin/reload` 手动触发，
加载后原子替换内部状态。

可以把热更新想象成火车换轨：列车（在途请求）用旧轨道跑完，新列车（新请求）
走新轨道——但和火车不同的是，这里不存在「新旧轨道同时断」的风险：配置校验
失败时旧轨道原封不动。

| 断言 | 机制 | 实测 |
|:---|:---|:---|
| key CRUD | POST /admin/keys → 1s 内可用 | 15ms |
| 热更新路由 | Registry 原子替换 + Provider 按需补建 | 200（不重启） |
| 压测重载 | 并发请求 + 同时 reload | 5193 请求零错误 |
| 坏配置 | 校验失败 → 旧配置继续 | 400 + 200 |

![minigw Admin API 与热更新](images/admin-hotreload.dataflow.svg)

> 🌐 **交互版**：本地打开
> [`images/admin-hotreload.dataflow.html`](images/admin-hotreload.dataflow.html)。

## When to Use

典型场景：多租户运维（远程管 key）、部署变更（远程改路由）、紧急禁用。

| 方案 | 差异 | 什么时候选它 |
|---|---|---|
| 重启 | 简单但断服务 | 开发环境 |
| Admin API + 热更（本篇） | 不重启、原子切换 | 生产形态 |
| 配置中心（Nacos 等） | 推送式 | 多实例大规模 |

## Quick Start

前置：ollama 运行（qwen3:4b）；mock 由 lab 拉起。

```bash
cd gateway/23_admin_hotreload
./admin_hotreload.sh            # 默认 all：apply（四断言）+ observe
./admin_hotreload.sh observe    # key CRUD + reload + 401 现场
./admin_hotreload.sh clean      # 删验收卡与 keys.db
```

## How It Works

### 热更新的原子替换

reloader 读 YAML → validator 校验 → 成功则 `self.current[name] = new_state`
（原子赋值，不删旧再建新）。

路由器引用 `registry` 对象——reload 后重建 Registry + 按需补建 Provider，

路由器引用 `registry` 对象——reload 后重建 Registry，按需补建新 Provider，原子赋值给 `router.registry`。在途请求用旧引用，不受影响。

### 坏配置的三层防线

yaml 解析失败 / validator 校验失败 / Provider 构建失败——任何一层报错都
保留旧配置继续服务并返回 400。旧配置是最后防线，永远不会被坏配置覆盖。

## Pitfalls & Q&A

**Q1：为什么 admin token 独立于业务 key？** 业务 key 管推理配额，admin token
管运维操作——权限模型完全不同。合并意味着泄漏一把推理 key 就能拿到运维权。

**Q2：热更新的「原子」是什么级别的原子？** 单个配置文件的加载和状态替换是
原子的（threading.Lock），但多个配置文件（templates + models）的批量 reload
不是——如果 templates 成功但 models 失败，templates 已更新。这是可接受的：

每个配置独立演进，部分更新比全部回滚简单。

**Q3：新 deployment 的 Provider 按需补建怎么处理旧 Provider？** 不删——旧
Provider 的连接池里可能有在途请求的连接。多余的 Provider 实例会被 GC 回收
（没有引用后）。

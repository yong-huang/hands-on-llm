# 11 · Jenkins / GitLab CI：把质量门禁装进流水线，双 agent 分层

> PR 门禁要快（分钟级给结论），nightly 要全（基准、长稳、门禁汇总）；有卡机器稀缺，所以
> 大部分用例必须在无卡容器跑。本篇交付一套可评审的流水线定义（Jenkins 双 agent + GitLab
> 同构版本）并把控制器 + 引导脚本真实跑通；agent 接入的最后一步在本机基础设施上被拦，
> 复跑步骤写在 How It Works 末尾。读完能回答：PR 门禁与 nightly 怎么分工、双 agent 标签
> 怎么接线、Jenkins 的初始化怎么做成代码。

## Background

测试开发的 CI 交付物不只是「会用 Jenkins 点构建」，而是三件东西：**流水线定义**（哪些阶段、
绑哪些机器、失败怎么归档）、**环境即代码**（Jenkins 本身的安装与节点配置能一键重建）、
**分层策略**（什么跑在 PR、什么跑在夜间、什么只在发版前跑）。

这三样都放进仓库，迁移 CI 平台时只有入口文件换（Jenkinsfile ↔ .gitlab-ci.yml），用例与脚本
零改动。

## What

- **`docker-compose.yml`**：controller（插件清单 + init.groovy.d 引导，Web 端口只绑
  127.0.0.1）+ nocard agent（控制器同款镜像跑 remoting.jar，演练环境拉不动 inbound-agent
  镜像）+ gpu 侧 = 内置节点打 `gpu builtin` 标签。
- **`init.groovy.d/boot.groovy`**（幂等引导，实跑通过）：admin 用户 + 演练授权（Unsecured，
  只绑本机回环；真实集群必须 FullControlOnceLoggedIn + API Token）、内置节点标签、
  JNLP 节点 nocard、agent secret 落盘。

  注意：workflow 插件的类在 init 阶段加载不了，任务创建必须走 REST（`jenkins_setup.groovy`
  的用途）或启动后的脚本控制台。
- **`Jenkinsfile`**（PR 门禁）：Stage 1 `nocard` 容器跑 `pytest -m nocard`（分钟级）→
  Stage 2 `gpu` 宿主机跑 MLX 矩阵 + 定位演练；JUnit 归档 + 失败归因顺序写死在流水线里。
- **`Jenkinsfile.nightly`**：无卡全量 → 有卡矩阵 + 定位演练 → 基准矩阵（GPU 独占）→
  性能回归门禁 → 短长稳（faults + 缩时 soak）→ `13_release_gate/gate.sh collect` 汇总。
- **`.gitlab-ci.yml`**：同构四阶段（verify / gpu / perf / gate），tags 对齐 nocard / gpu，
  性能与门禁只在 schedule 触发。
- **实跑记录**（本机，OrbStack + Jenkins 2.580.3）：controller 引导全绿（realm / 标签 /
  节点 / secret 落盘）。

  REST 链路验证通过（crumb + session cookie、403 的两种成因）。remoting agent 握手被
  `invalid X-Instance-Identity` 拦下（根因与复跑步骤见 How It Works 末尾）。

## When to Use

- 给团队搭 CI：从本篇拿 compose + boot.groovy 起步，改插件清单与标签即可。
- 评审别人的流水线：对照 Jenkinsfile 的阶段绑标签与失败归档，问三个问题——PR 上跑什么、
  夜里跑什么、红了先看哪。
- 平台迁移 Jenkins ↔ GitLab：两份定义同构，迁移成本应接近零；做不到就是流水线里藏了平台
  特有的逻辑，先 refactor 再迁。

## Quick Start

```bash
cd qa/11_ci_cd
docker compose -p qa-jenkins up -d controller   # 首次启动装插件 + 跑 boot.groovy（约 1 分钟）
docker exec qa-jenkins-controller cat /var/jenkins_home/nocord.secret   # agent secret
docker compose -p qa-jenkins up -d nocard-agent  # agent 用 secret 接入
# 建任务与触发构建：REST（见 README「实跑记录」）或 Web UI http://127.0.0.1:8088（admin / qa-admin-2026）
docker compose -p qa-jenkins down -v            # 清掉演练实例
```

## How It Works

### PR 门禁与 nightly 的分工（Jenkinsfile 的骨架）

| 流水线 | 阶段 | agent | 时长目标 |
|:---|:---|:---|:---|
| Jenkinsfile（PR） | nocard 用例（容器）→ gpu 矩阵 + 定位演练 | `nocard` → `gpu` | < 10 分钟 |
| Jenkinsfile.nightly | 无卡全量 → 有卡矩阵 → 基准 → 回归门禁 → 短长稳 → 发布门禁 | `nocard` / `gpu` | 数小时（夜里） |
| .gitlab-ci.yml | verify / gpu / perf / gate 同构 | tags: nocard / gpu | 同上 |

失败归因顺序写进流水线 post：**先看 nocard（快、不依赖加速器），再看 gpu 矩阵**；nightly
红了先看 Stage View 的红格子，再进对应数据卡。

### 实跑记录（本机演练，含三处基础环境坑）

1. **`mapfile` 不存在**：macOS 自带 bash 3.2 没有 mapfile（13_release_gate 的 gate.sh 也踩了
   同一个坑）——数组初始化用 word-splitting。
2. **新版 Jenkins 的认证模型**：`HudsonPrivateSecurityRealm` 创建的 admin，密码 + Basic Auth
   不能做写操作（必须 API Token）；演练实例用 `AuthorizationStrategy.Unsecured` + 只绑
   127.0.0.1 绕过，POST 还要带 crumb，且 crumb 必须与同一个 cookie 会话绑定
   （`crumbIssuer` 和写请求用同一个 CookieJar）。
3. **remoting 握手被 identity 校验拦下**：agent 日志报
   `tcpSlaveAgentListener/ appears to be publishing an invalid X-Instance-Identity`，而该端点
   响应里确实没有身份头。

   同一份 war 解出的 remoting 与控制器协议版本一致，排除版本错配；根因指向本机 OrbStack
   半坏状态（同日出现 rootfs 挂载失败与容器间写入失败）。

   **复跑步骤**：健康机器上 `docker compose down -v && up -d`，boot.groovy 完成后取 secret
   启动 agent（日志应出现 `Successfully connected`），再按 `jenkins_setup.groovy` 建任务触发。

### 引导即代码的三条纪律

- **幂等**：boot.groovy 对已存在的配置只补齐（先判 `getNode` / `labelString.contains`），
  重启不覆盖人工改动。

- **分阶段**：init 阶段只做核心类能做的事。workflow 插件的类加载不了，任务创建放启动后的
  REST / 脚本控制台——init 里抛异常会让整个 Jenkins 启动失败（实测踩过）。

- **演练与生产的边界写清楚**：Unsecured + 127.0.0.1 是演练配置；生产 = FullControlOnceLoggedIn
  + API Token + 正式入口域名。

## Pitfalls & Q&A

**Q: 为什么 gpu 侧用内置节点打标签，而不是第二个容器？**
真实集群里 gpu 侧是物理机宿主机 agent（MLX / 驱动装在宿主机）。演练机把内置节点标成
`gpu builtin` 验证的是「标签路由」这条机制；真正的 MLX 作业属于 GPU 宿主机，容器里跑不了。

**Q: nocard agent 为什么用控制器镜像跑 remoting.jar，而不是 inbound-agent 镜像？**
演练环境拉不动 inbound-agent（daemon 出网不稳，Pulling fs layer 卡死）。

`jenkins.war` 没有 `agent` 子命令，但 `WEB-INF/lib/remoting-*.jar` 就是完整 remoting：解出来
直接 `java -jar` 跑，参数与 inbound-agent 一致（`-url / -secret / -name / -workDir`）。

**Q: PR 门禁为什么不跑基准？**
基准要 GPU 独占 + 同温（项目 06 的采样纪律），在共享的 PR 机器上数字不可比还互相踩。

基准只在 nightly 的 GPU 独占窗口跑，PR 上只跑「能几分钟内给出红/绿」的用例。

**Q: 插件清单宁少勿多，怎么定边界？**
以 Jenkinsfile 用到的步骤反推（junit / docker-workflow / workflow-aggregator / git…），
再加运维必需（matrix-auth / mailer）。清单里多一个插件就多一份升级冲突面；界面上补装
比事后排冲突便宜。

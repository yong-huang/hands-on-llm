/* boot.groovy — Jenkins 首次启动引导（幂等）：安全域 + 双 agent 节点 + 演示流水线 + agent secret 落盘。
 * 注意：插件类（WorkflowJob 等）不用 import 编译期解析（init 阶段类路径不全），一律 Class.forName。 */
import jenkins.model.*
import hudson.security.*
import hudson.model.*
import hudson.slaves.*

def j = Jenkins.get()

/* 1) 安全域：admin 用户（UI 登录用）；授权在演练实例上取 Unsecured——
 * 新版 Jenkins 拒绝「密码 + Basic」做写操作（必须 API Token），Unsecured 让 REST 引导可用。
 * 仅监听宿主 127.0.0.1 映射端口；真实集群必须 FullControlOnceLoggedIn + API Token。 */
if (j.getSecurityRealm() == null || j.getSecurityRealm().getClass().getSimpleName() == "AbsentSecurityRealm" ||
    !(j.getAuthorizationStrategy() instanceof AuthorizationStrategy.Unsecured)) {
    def newRealm = new HudsonPrivateSecurityRealm(false)
    newRealm.createAccount("admin", System.getenv("JENKINS_ADMIN_PW") ?: "qa-admin-2026")
    j.setSecurityRealm(newRealm)
    j.setAuthorizationStrategy(new AuthorizationStrategy.Unsecured())
    j.save()
    println("[boot] realm created (admin); authz = Unsecured（演练，仅本机端口）")
}

/* 2) 内置节点追加 gpu 标签 */
if (!(j.labelString.contains("gpu"))) {
    j.setLabelString(((j.labelString ?: "") + " gpu builtin").trim())
    j.save()
    println("[boot] built-in labeled: " + j.labelString)
}

/* 3) nocard 节点（JNLP）：新版 Jenkins 已移除多参构造器，用三参 + setter */
if (j.getNode("nocard") == null) {
    def node = new DumbSlave("nocard", "/home/jenkins/agent", new JNLPLauncher())
    node.setNodeDescription("容器 inbound agent（无卡用例）")
    node.setNumExecutors(1)
    node.setMode(Node.Mode.EXCLUSIVE)
    node.setLabelString("nocard docker")
    node.setRetentionStrategy(new RetentionStrategy.Always())
    j.addNode(node)
    println("[boot] node nocard created")
}

/* 4) agent secret 落盘，宿主机经 docker exec 取走后交给 inbound-agent */
def noc = j.getComputer("nocord")
if (noc != null) {
    new File("/var/jenkins_home/nocord.secret").text = noc.getJnlpMac()
    println("[boot] nocard secret written")
}

/* 流水线任务不在 init 阶段建：这一阶段看不到 workflow 插件的类，抛异常会让 Jenkins 启动失败。
 * 演示任务由驱动脚本（jenkins_setup.sh）在首次启动后经 REST 创建。 */
println("[boot] done (job creation deferred to REST)")

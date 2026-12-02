/* jenkins_setup.groovy — 幂等的后续引导：演示流水线任务 qa-pr-gate。
 * 与 boot.groovy 分开：workflow 插件的类在 init 阶段加载不了，任务创建放这里，
 * 由 jenkins_setup.sh 在控制器就绪后经 REST 提交。 */
import jenkins.model.*
import org.jenkinsci.plugins.workflow.job.WorkflowJob
import org.jenkinsci.plugins.workflow.cps.CpsFlowDefinition

def j = Jenkins.get()
def demoScript = '''pipeline {
    agent none
    options { timestamps() }
    stages {
        stage('nocard 用例（容器）') {
            agent { label 'nocard' }
            steps {
                sh 'command -v docker >/dev/null && echo "agent 有 docker CLI" || echo "agent 无 docker CLI"'
                sh 'docker run --rm -v "$PWD/out:/out" qa-nocard 2>&1 | tail -3 || echo "（容器执行失败，见上）"'
                sh 'cat "$PWD/out/backend.txt" 2>/dev/null || echo "backend.txt 未产生"'
            }
        }
        stage('gpu 标签路由验证') {
            agent { label 'gpu' }
            steps {
                sh 'echo "gpu 侧 agent: $(hostname)"; echo "真实 MLX 作业属于 GPU 宿主机 agent；本次演练只验证标签路由"'
            }
        }
    }
}'''
def job = j.getItem("qa-pr-gate")
if (job == null) {
    job = j.createProject(WorkflowJob.class, "qa-pr-gate")
    job.setDefinition(new CpsFlowDefinition(demoScript, true))
    job.save()
    println("[setup] job qa-pr-gate created")
} else {
    println("[setup] job qa-pr-gate exists")
}

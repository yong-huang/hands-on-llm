#!/usr/bin/env bash
# =============================================================================
# 09 · Kueue 队列调度 —— 配额内的批量任务排队：跑 2 等 1
#
# 用法：./kueue_queue.sh [apply|observe|clean|all]   （默认 all）
#   apply   在 ai-infra 集群安装 Kueue（GitHub release 静态清单）
#   observe ClusterQueue/LocalQueue 定义 → 3 个各要 2 卡的 Job → 队列行为
#   clean   删除 Job 与 Kueue
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"
KUBECTL="$(command -v kubectl || echo kubectl)"
QUEUE="godot-lq"

cluster_ok() { kind get clusters 2>/dev/null | grep -qx "ai-infra"; }

do_apply() {
    step "apply" "校验 ai-infra 集群在线（实验 07 创建）"
    cluster_ok || { echo "错误：集群不存在（./ ../07_kind_gpu_resource/kind_gpu_resource.sh apply）" >&2; exit 1; }
    # 多集群机器上 context 会被其他工具切走，实验开头强制切回
    kubectl config use-context kind-ai-infra >/dev/null 2>&1 || true
    export KUBECONFIG="${HOME}/.kube/config"
}

install_kueue() {
    local ver="v0.10.2"
    step "install" "安装 Kueue ${ver}（静态清单，镜像走 DaoCloud 源，约 2 分钟）"
    if [ "$(kubectl get deploy kueue-controller-manager -n kueue-system \
        -o jsonpath='{.status.conditions[?(@.type=="Available")].status}' 2>/dev/null)" = "True" ]; then
        echo "Kueue 已就绪，跳过安装"
        return 0
    fi
    # registry.k8s.io 的 chart/blob 后端按 GeoDNS 解析，国内常被解析到
    # Google 端点（asia-east1-docker.pkg.dev）直连超时。绕开 OCI chart：
    # 改用 GitHub release 的静态清单，镜像统一替换为 DaoCloud 的
    # registry.k8s.io 全路径代理（k8s.m.daocloud.io）。GitHub 偶发断连，
    # 加激进重试（实测时好时坏，重试能过）。
    mkdir -p "$TMP"
    curl -fsSL --retry 8 --retry-all-errors --retry-delay 2 --connect-timeout 15 \
        -o "$TMP/kueue-manifests.yaml" \
        "https://github.com/kubernetes-sigs/kueue/releases/download/${ver}/manifests.yaml"
    sed "s|registry.k8s.io/|k8s.m.daocloud.io/|g" \
        "$TMP/kueue-manifests.yaml" > "$TMP/kueue-manifests.local.yaml"
    # 节点内 containerd 直连镜像源会卡死（host docker 却正常）——
    # 先在 host 拉取，再 docker save 注入节点。不走 `kind load docker-image`：
    # 其内部用 ctr --all-platforms 导入，在 OrbStack 上报
    # "content digest not found"（save 导出的只有单平台 blob）。
    docker pull -q "k8s.m.daocloud.io/kueue/kueue:${ver}" > /dev/null
    docker pull -q "k8s.m.daocloud.io/kubebuilder/kube-rbac-proxy:v0.16.0" > /dev/null
    for img in "k8s.m.daocloud.io/kueue/kueue:${ver}" \
               "k8s.m.daocloud.io/kubebuilder/kube-rbac-proxy:v0.16.0"; do
        docker save "$img" | docker exec -i ai-infra-control-plane \
            ctr --namespace=k8s.io images import - > /dev/null
    done
    kubectl apply --server-side -f "$TMP/kueue-manifests.local.yaml" > /dev/null
    # 清掉卡在镜像拉取上的旧 pod，让 ReplicaSet 立即用本地镜像重建
    kubectl delete pod -n kueue-system -l control-plane=controller-manager \
        --ignore-not-found > /dev/null 2>&1 || true
    kubectl wait --for=condition=Available deploy/kueue-controller-manager \
        -n kueue-system --timeout=300s > /dev/null
    echo "Kueue ${ver} 就绪（镜像源 k8s.m.daocloud.io，经 kind load 注入）"
}

do_observe() {
    install_kueue

    step "observe" "定义 ClusterQueue（nvidia.com/gpu 配额 4）与 LocalQueue"
    mkdir -p "$TMP"
    cat > "$TMP/kueue-resources.yaml" <<EOF
apiVersion: kueue.x-k8s.io/v1beta1
kind: ClusterQueue
metadata:
  name: gpu-cq
spec:
  namespaceSelector: {}
  resourceGroups:
    - coveredResources: ["nvidia.com/gpu", "cpu", "memory"]
      flavors:
        - name: default-flavor
          resources:
            - name: nvidia.com/gpu
              nominalQuota: 4
            - name: cpu
              nominalQuota: 32
            - name: memory
              nominalQuota: 64Gi
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: ResourceFlavor
metadata:
  name: default-flavor
---
apiVersion: kueue.x-k8s.io/v1beta1
kind: LocalQueue
metadata:
  name: $QUEUE
  namespace: default
spec:
  clusterQueue: gpu-cq
EOF
    ${KUBECTL} apply -f "$TMP/kueue-resources.yaml"
    sleep 2

    step "observe" "提交 3 个 Job（各要 2 卡）——容量 4：跑 2 等 1"
    echo "[看什么] 前两个 Job 被 admit 进入 Running，第三个保持 Pending（排队）"
    for i in 1 2 3; do
        # queue-name 必须在创建时打好：kueue 的 webhook 把已建 Job 的
        # queue-name 视为不可变字段，事后 label 会被拒（实测踩过）；
        # suspend 置 true，由 Kueue admit 后自动恢复
        cat > "$TMP/train-$i.yaml" <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: train-$i
  labels:
    kueue.x-k8s.io/queue-name: $QUEUE
spec:
  suspend: true
  template:
    spec:
      restartPolicy: Never
      containers:
        - name: runner
          image: registry.k8s.io/pause:3.10
          resources:
            requests:
              nvidia.com/gpu: 2
            limits:
              nvidia.com/gpu: 2
EOF
        ${KUBECTL} apply -f "$TMP/train-$i.yaml" > /dev/null
    done
    sleep 12

    echo
    printf "%-10s %-12s %s\n" "JOB" "ADMITTED" "SUSPENDED"
    for i in 1 2 3; do
        # kueue v0.10 把 Admitted 条件打在 Workload 上（名称 job-<job名>-<hash>），
        # Job 对象本身没有这个 condition——从 Workload 侧读取准入状态
        adm=$(${KUBECTL} get workload -o json 2>/dev/null | python3 -c "
import json, sys
wl = json.load(sys.stdin).get('items', [])
m = [w for w in wl if w['metadata']['name'].startswith('job-train-$i-')]
conds = m[0]['status'].get('conditions', []) if m else []
a = [c for c in conds if c.get('type') == 'Admitted']
print(a[0].get('status', 'False') if a else 'False')
")
        sus=$(${KUBECTL} get job "train-$i" -o jsonpath='{.spec.suspend}' 2>/dev/null)
        printf "train-%s   %-12s %s\n" "$i" "${adm:-False}" "$sus"
    done
    echo
    echo "[解读] 前 2 个任务消耗全部 4 卡配额被 admit；第 3 个被 Kueue 挂起排队——"
    echo "       这就是 Gang Scheduling 之外，AI 批任务『配额内排序』的核心价值。"
}

do_clean() {
    step "clean" "删除实验 Job 与 Kueue"
    ${KUBECTL} delete job train-1 train-2 train-3 --ignore-not-found 2>/dev/null || true
    ${KUBECTL} delete ns kueue-system --ignore-not-found 2>/dev/null || true
    ${KUBECTL} delete localqueue $QUEUE -n default --ignore-not-found 2>/dev/null || true
    ${KUBECTL} delete clusterqueue gpu-cq --ignore-not-found 2>/dev/null || true
    echo "已清理。"
}

main() {
    local target="${1:-all}"
    case "${target}" in
        apply)   do_apply ;;
        observe) do_observe ;;
        clean)   do_clean ;;
        all)     do_apply; do_observe ;;
        *) echo "可用: apply | observe | clean | all" >&2; exit 1 ;;
    esac
}

main "$@"

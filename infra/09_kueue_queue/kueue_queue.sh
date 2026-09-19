#!/usr/bin/env bash
# =============================================================================
# 09 · Kueue 队列调度 —— 配额内的批量任务排队：跑 2 等 1
#
# 用法：./kueue_queue.sh [apply|observe|clean|all]   （默认 all）
#   apply   在 ai-infra 集群安装 Kueue（helm）
#   observe ClusterQueue/LocalQueue 定义 → 3 个各要 2 卡的 Job → 队列行为
#   clean   删除 Job 与 Kueue
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"
KUBECTL="$HOME/anaconda3/bin/kubectl"
QUEUE="godot-lq"

cluster_ok() { kind get clusters 2>/dev/null | grep -qx "ai-infra"; }

do_apply() {
    step "apply" "校验 ai-infra 集群在线（实验 07 创建）"
    cluster_ok || { echo "错误：集群不存在（./ ../07_kind_gpu_resource/kind_gpu_resource.sh apply）" >&2; exit 1; }
    export KUBECONFIG="${HOME}/.kube/config"
}

install_kueue() {
    step "install" "helm 安装 Kueue（OCI chart，约 2~3 分钟）"
    helm repo list 2>/dev/null | grep -q kueue || true
    helm upgrade --install kueue oci://registry.k8s.io/kueue/charts/kueue \
        --namespace kueue-system --create-namespace \
        --set controllerManager.manager.image.repository=registry.k8s.io/kueue/kueue \
        --wait --timeout 300s 2>&1 | tail -3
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
kind: LocalQueue
metadata:
  name: $QUEUE
  namespace: default
spec:
  clusterQueue: gpu-cq
EOF
    $HOME/anaconda3/bin/kubectl apply -f "$TMP/kueue-resources.yaml"
    sleep 2

    step "observe" "提交 3 个 Job（各要 2 卡）——容量 4：跑 2 等 1"
    echo "[看什么] 前两个 Job 被 admit 进入 Running，第三个保持 Pending（排队）"
    for i in 1 2 3; do
        $HOME/anaconda3/bin/kubectl create job "train-$i" \
            --image=registry.k8s.io/pause:3.10 -n default >/dev/null 2>&1 || true
        $HOME/anaconda3/bin/kubectl label job "train-$i" "kueue.x-k8s.io/queue-name=$QUEUE" >/dev/null
        $HOME/anaconda3/bin/kubectl patch job "train-$i" --type=json \
            -p="[{'op':'add','path':'/spec/template/spec/containers/0/resources','value':{'requests':{'nvidia.com/gpu':'2'}}}]" >/dev/null
    done
    sleep 12

    echo
    printf "%-10s %-12s %s\n" "JOB" "ADMITTED" "SUSPENDED"
    for i in 1 2 3; do
        adm=$($HOME/anaconda3/bin/kubectl get job "train-$i" -o jsonpath='{.status.conditions[?(@.type=="Admitted")].status}' 2>/dev/null)
        sus=$($HOME/anaconda3/bin/kubectl get job "train-$i" -o jsonpath='{.spec.suspend}' 2>/dev/null)
        printf "train-%s   %-12s %s\n" "$i" "${adm:-False}" "$sus"
    done
    echo
    echo "[解读] 前 2 个任务消耗全部 4 卡配额被 admit；第 3 个被 Kueue 挂起排队——"
    echo "       这就是 Gang Scheduling 之外，AI 批任务『配额内排序』的核心价值。"
}

do_clean() {
    step "clean" "删除实验 Job 与 Kueue"
    $HOME/anaconda3/bin/kubectl delete job train-1 train-2 train-3 --ignore-not-found 2>/dev/null || true
    helm uninstall kueue -n kueue-system 2>/dev/null | tail -1 || true
    $HOME/anaconda3/bin/kubectl delete localqueue $QUEUE -n default --ignore-not-found 2>/dev/null || true
    $HOME/anaconda3/bin/kubectl delete clusterqueue gpu-cq --ignore-not-found 2>/dev/null || true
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

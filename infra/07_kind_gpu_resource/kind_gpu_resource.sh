#!/usr/bin/env bash
# =============================================================================
# 07 · Kind 集群 + GPU 资源上报 —— 调度的前提：资源先"可见"
#
# NVIDIA device plugin 需要真实 N 卡（Mac 无）——平移方案：用 node status
# patch 注入 nvidia.com/gpu 仿真容量。调度语义（请求/分配/过滤）与真实集群
# 完全一致，差异只在资源真伪（README 对照标注）。
#
# 用法：./kind_gpu_resource.sh [apply|observe|clean|all]   （默认 all）
#   apply   创建/复用 Kind 集群 + 注入仿真 GPU 容量
#   observe 验收：kubectl 查询 GPU 资源可见 + 试调一个 GPU Pod
#   clean   删除 Kind 集群
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"

conf() { python3 -c "
import sys, os, yaml
d = yaml.safe_load(open('configs/kind-cluster.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(os.path.expanduser(d) if isinstance(d, str) else d)
" "$1"; }

cluster_up() {
    local name i
    name=$(conf cluster_name)
    kind get clusters 2>/dev/null | grep -qx "$name" && return 0
    echo "创建 Kind 集群 ${name}（首次拉取节点镜像约 2~3 分钟）..."
    kind create cluster --name "$name" --image "kindest/node:$(conf k8s_version)" >/dev/null 2>&1
    # kind create 返回时节点已 Ready，但 default ServiceAccount 由
    # kube-controller-manager 异步创建（晚数秒）——立即建 Pod 会报
    # Forbidden: serviceaccount "default" not found。等它出现再返回。
    for i in $(seq 1 30); do
        kubectl get sa default -n default >/dev/null 2>&1 && return 0
        sleep 2
    done
    echo "错误：等待 default ServiceAccount 超时（60s）" >&2
    exit 1
}

patch_gpu() {
    local node key count
    node="$(kubectl get nodes -o jsonpath='{.items[0].metadata.name}')"
    key="$(conf fake_gpu.key)"
    count="$(conf fake_gpu.count)"
    # node status 的 capacity/allocatable 可以直接 patch（真实集群由 device plugin 上报）
    kubectl patch node "$node" --subresource=status --type=json \
        -p="[{'op':'add','path':'/status/capacity/${key//\//~1}','value':'$count'},
             {'op':'add','path':'/status/allocatable/${key//\//~1}','value':'$count'}]" >/dev/null
    echo "已注入仿真资源：${key} = ${count}（节点 ${node}）"
}

do_apply() {
    step "apply" "创建/复用 Kind 集群（k8s $(conf k8s_version)）"
    command -v kind >/dev/null || { echo "错误：缺 kind（brew install kind）" >&2; exit 1; }
    cluster_up
    # 本机常驻多个 kind 集群（k8s-learn/member-ap…），context 会被其他工具
    # 切走——每个实验开头强制切回，防止打到别人的集群上
    kubectl config use-context "kind-$(conf cluster_name)" >/dev/null 2>&1 || true

    step "apply" "注入仿真 GPU 资源（NVIDIA device plugin 的平移仿真）"
    patch_gpu
}

do_observe() {
    step "observe" "验收 1：GPU 资源可见（对照清单验收线）"
    local key
    key="$(conf fake_gpu.key)"
    echo "[看什么] kubectl 输出里出现 $key —— 资源可见，Pod 才能请求它"
    kubectl get nodes -o json | \
        python3 -c "
import json, sys
n = json.load(sys.stdin)['items'][0]
cap = n['status'].get('capacity', {})
alloc = n['status'].get('allocatable', {})
print('capacity   :', cap.get('$key', '无'))
print('allocatable:', alloc.get('$key', '无'))"

    step "observe" "验收 2：请求 GPU 的 Pod 成功调度并 Running"
    echo "[看什么] Pod 是否被调度（真实集群这里会跑 CUDA 程序；Mac 上验证调度语义）"
    cat > "$TMP/gpu-smoke.yaml" <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: gpu-smoke
spec:
  restartPolicy: Never
  containers:
    - name: pause
      image: registry.k8s.io/pause:3.10
      resources:
        requests:
          $key: 1
        limits:
          $key: 1
  nodeSelector:
    kubernetes.io/os: linux
EOF
    kubectl apply -f "$TMP/gpu-smoke.yaml" >/dev/null
    kubectl wait --for=condition=Ready pod/gpu-smoke --timeout=60s >/dev/null \
        && echo "gpu-smoke Pod Running ✓（仿真 GPU 分配成功）"
    kubectl delete pod gpu-smoke --now >/dev/null 2>&1 || true
}

do_clean() {
    step "clean" "删除 Kind 集群"
    kind delete cluster --name "$(conf cluster_name)" 2>/dev/null || true
    echo "已删除。实验 08/09 会自行重建。"
}

main() {
    local target="${1:-all}"
    case "${target}" in
        apply)   do_apply ;;
        observe) do_apply; do_observe ;;
        clean)   do_clean ;;
        all)     do_apply; do_observe ;;
        *) echo "可用: apply | observe | clean | all" >&2; exit 1 ;;
    esac
}

main "$@"

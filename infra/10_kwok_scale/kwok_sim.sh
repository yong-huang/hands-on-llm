#!/usr/bin/env bash
# =============================================================================
# 10 · KWOK 模拟大规模 GPU 集群 —— 800 张"虚拟卡"的调度压力测试
#
# 用法：./kwok_sim.sh [apply|observe|clean|all]   （默认 all）
#   apply   安装 KWOK（brew）→ 创建模拟集群 → 100 个 8 卡节点
#   observe 50 个 GPU Pod 正常分发 + 100 个 8 卡 Pod 压穿容量制造排队潮
#   clean   销毁模拟集群
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
CLUSTER="ai-infra-sim"
NODES=100
GPUS_PER_NODE=8
HOGS=100            # 8 卡压测 Pod 数：50×1 + 100×8 = 850 卡 > 800 卡容量，必有排队
TMP="tmp"

do_apply() {
    step "apply" "校验 kwokctl（brew install kwok）"
    command -v kwokctl >/dev/null || { echo "错误：kwokctl 未安装" >&2; exit 1; }
    echo "✓ $(kwokctl version 2>/dev/null | head -1)"
}

create_sim_cluster() {
    local name="$1"
    if kwokctl get clusters 2>/dev/null | grep -qx "$name"; then
        echo "集群 $name 已存在，复用"
        return 0
    fi
    kwokctl create cluster --name "$name" --runtime docker 2>&1 | tail -2
}

patch_gpu() { # $1=节点名
    kubectl patch node "$1" --subresource=status --type=json \
        -p="[{'op':'add','path':'/status/capacity/nvidia.com~1gpu','value':'$GPUS_PER_NODE'},
             {'op':'add','path':'/status/allocatable/nvidia.com~1gpu','value':'$GPUS_PER_NODE'}]" >/dev/null
}

do_observe() {
    create_sim_cluster "$CLUSTER"
    kubectl config use-context "kwok-$CLUSTER" >/dev/null
    # kwokctl 的配置可能残留而容器已丢（如宿主机重启后）——先探活，
    # API 持续不通就删掉重建，避免在僵尸集群上空跑。新建集群的 API
    # 需要几秒才监听，探活要带重试，不能一次定生死
    local ok="" i
    for i in $(seq 1 12); do
        kubectl get --raw /readyz >/dev/null 2>&1 && { ok=1; break; }
        sleep 5
    done
    if [ -z "$ok" ]; then
        echo "sim 集群 API 不通（配置残留、容器已失），删除重建..."
        kwokctl delete cluster --name "$CLUSTER" >/dev/null 2>&1 || true
        create_sim_cluster "$CLUSTER"
        kubectl config use-context "kwok-$CLUSTER" >/dev/null
    fi

    step "observe" "伪造 $NODES 个 ${GPUS_PER_NODE} 卡节点"
    local i ready have
    # 节点由 kwokctl scale 批量创建（名称 gpu-node-000 起）；脚本早期版本
    # 误删了这一步，导致 patch 循环空转、全程 0 节点
    have=$(kubectl get nodes -o name 2>/dev/null | grep -c . || true)
    if [ "$have" -lt "$NODES" ]; then
        echo "当前节点 $have 个，scale 到 $NODES ..."
        # --name 是 kwokctl 的全局旗标，必须放在 scale 子命令之前
        # （子命令后置时它不解析，会去找默认集群 kwok 的配置而报错）
        kwokctl --name "$CLUSTER" scale node gpu-node \
            --replicas "$NODES" --serial-length 3 2>&1 | tail -1
    fi
    for i in $(seq 0 $((NODES - 1))); do
        printf -v nodename "gpu-node-%03d" "$i"
        kubectl get node "$nodename" >/dev/null 2>&1 || continue
        patch_gpu "$nodename" || true
    done
    # 等 KWOK stage 把节点置 Ready（100 个约十几秒）
    ready=0
    for i in $(seq 1 30); do
        ready=$(kubectl get nodes 2>/dev/null | grep -c Ready || true)
        [ "$ready" -ge "$NODES" ] && break
        sleep 2
    done
    echo "Ready 节点：${ready}（其中 GPU 节点已注入容量）"

    mkdir -p "$TMP"
    step "observe" "提交 50 个 GPU Pod（每 Pod 1 卡）"
    for i in $(seq 1 50); do
        printf -v pname "train-job-%03d" "$i"
        cat > "$TMP/$pname.yaml" <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: $pname
spec:
  restartPolicy: Never
  containers:
    - name: p
      image: registry.k8s.io/pause:3.10
      resources:
        requests:
          nvidia.com/gpu: 1
        limits:
          nvidia.com/gpu: 1
EOF
        kubectl apply -f "$TMP/$pname.yaml" >/dev/null
    done
    sleep 15
    echo "Running：$(kubectl get pods --field-selector status.phase=Running 2>/dev/null | grep -c train-job || true) / 50"
    echo "Pending：$(kubectl get pods --field-selector status.phase=Pending 2>/dev/null | grep -c train-job || true)"

    step "observe" "资源耗尽行为：${HOGS} 个 8 卡 Pod 压穿全部容量"
    for i in $(seq 1 $HOGS); do
        printf -v pname "hog-%03d" "$i"
        cat > "$TMP/$pname.yaml" <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: $pname
spec:
  restartPolicy: Never
  containers:
    - name: p
      image: registry.k8s.io/pause:3.10
      resources:
        requests:
          nvidia.com/gpu: ${GPUS_PER_NODE}
        limits:
          nvidia.com/gpu: ${GPUS_PER_NODE}
EOF
        kubectl apply -f "$TMP/$pname.yaml" >/dev/null
    done
    sleep 15
    local hog_run hog_pend
    hog_run=$(kubectl get pods --field-selector status.phase=Running 2>/dev/null | grep -c hog || true)
    hog_pend=$(kubectl get pods --field-selector status.phase=Pending 2>/dev/null | grep -c hog || true)
    echo "8 卡 Pod：Running $hog_run / ${HOGS}，Pending $hog_pend"
    echo "全部 Pod：$(kubectl get pods 2>/dev/null | grep -cE 'train-job|hog') 个（总需求 $((50 + HOGS * GPUS_PER_NODE)) 卡 > 容量 $((NODES * GPUS_PER_NODE)) 卡，Pending 即排队潮）"
}

do_clean() {
    step "clean" "销毁模拟集群"
    kwokctl delete cluster --name "$CLUSTER" 2>/dev/null || true
    echo "已销毁 ${CLUSTER}。"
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

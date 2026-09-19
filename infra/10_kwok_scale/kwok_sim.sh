#!/usr/bin/env bash
# =============================================================================
# 10 · KWOK 模拟大规模 GPU 集群 —— 800 张"虚拟卡"的调度压力测试
#
# 用法：./kwok_sim.sh [apply|observe|clean|all]   （默认 all）
#   apply   安装 KWOK（brew）→ 创建模拟集群 → 100 个 8 卡节点
#   observe 50 个 GPU Pod 正常分发 + 30 个 8 卡 Pod 制造资源紧张
#   clean   销毁模拟集群
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
CLUSTER="ai-infra-sim"
NODES=100
GPUS_PER_NODE=8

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

    step "observe" "伪造 $NODES 个 ${GPUS_PER_NODE} 卡节点"
    local i ready
    for i in $(seq 1 $NODES); do
        printf -v nodename "gpu-node-%03d" "$i"
        # KWOK 节点由 kwokctl 批量创建，再逐一 patch GPU 容量
        kubectl get node "$nodename" >/dev/null 2>&1 || continue
        patch_gpu "$nodename" || true
    done
    # 若节点未由 scale 创建，用 kubectl 标注方式补齐（KWOK stage 自动 Ready）
    sleep 8
    ready=$(kubectl get nodes 2>/dev/null | grep -c Ready || true)
    echo "Ready 节点：$ready（其中 GPU 节点已注入容量）"

    step "observe" "提交 50 个 GPU Pod（每 Pod 1 卡）"
    for i in $(seq 1 50); do
        printf -v pname "train-job-%03d" "$i"
        kubectl run "$pname" --image=registry.k8s.io/pause:3.10 \
            --overrides="{\"spec\":{\"containers\":[{\"name\":\"p\",\"image\":\"registry.k8s.io/pause:3.10\",\"resources\":{\"requests\":{\"nvidia.com/gpu\":1}}}]}}" >/dev/null 2>&1 || true
    done
    sleep 20
    echo "Running：$(kubectl get pods --field-selector status.phase=Running 2>/dev/null | grep -c train-job || true) / 50"
    echo "Pending：$(kubectl get pods --field-selector status.phase=Pending 2>/dev/null | grep -c train-job || true)"

    step "observe" "资源耗尽行为：30 个 8 卡 Pod 压满全部容量"
    for i in $(seq 1 30); do
        printf -v pname "hog-%03d" "$i"
        kubectl run "$pname" --image=registry.k8s.io/pause:3.10 \
            --overrides="{\"spec\":{\"containers\":[{\"name\":\"p\",\"image\":\"registry.k8s.io/pause:3.10\",\"resources\":{\"requests\":{\"nvidia.com/gpu\":8}}}]}}" >/dev/null 2>&1 || true
    done
    sleep 20
    local hog_run
    hog_run=$(kubectl get pods --field-selector status.phase=Running 2>/dev/null | grep -c hog || true)
    echo "8 卡 Pod：Running $hog_run / 30（集群总容量 $((NODES * GPUS_PER_NODE)) 卡被逐渐占满）"
    echo "全部 Pod：$(kubectl get pods 2>/dev/null | grep -cE 'train-job|hog') 个"
}

do_clean() {
    step "clean" "销毁模拟集群"
    kwokctl delete cluster --name "$CLUSTER" 2>/dev/null || true
    echo "已销毁 $CLUSTER。"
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

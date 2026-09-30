#!/usr/bin/env bash
# =============================================================================
# 08 · GPU Pod 调度与资源隔离 —— 请求满足则 Running，超卖则 Pending
#
# 前置：实验 07 的集群与仿真 GPU 容量（nvidia.com/gpu=4）。
# 用法：./gpu_scheduling.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验集群在线 + GPU 容量仍在
#   observe 恰好满足（1 卡）→ Running；超卖（8 卡）→ Pending 事件归因
#   clean   删除实验 Pod
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
TMP="tmp"
conf() { python3 -c "
import sys, os, yaml
d = yaml.safe_load(open('configs/gpu-pod.yaml'))
for k in sys.argv[1].split('.'): d = d[int(k)] if isinstance(d, list) else d[k]
print(os.path.expanduser(d) if isinstance(d, str) else d)
" "$1"; }

KUBECTL="kubectl"
KEY="nvidia.com/gpu"

cluster_ok() {
    kind get clusters 2>/dev/null | grep -qx "ai-infra" &&
        "$KUBECTL" get node -o json 2>/dev/null | python3 -c "
import json, sys
cap = json.load(sys.stdin)['items'][0]['status'].get('capacity', {})
exit(0 if cap.get('$KEY') else 1)"
}

do_apply() {
    step "apply" "校验集群与仿真 GPU 容量"
    # 多集群机器上 context 会被其他工具切走，实验开头强制切回
    kubectl config use-context kind-ai-infra >/dev/null 2>&1 || true
    cluster_ok && echo "✓ 集群在线且 GPU 容量可见" || {
        echo "集群/GPU 容量缺失，自动重建（实验 07 流程）..."
        ( cd ../07_kind_gpu_resource && ./kind_gpu_resource.sh apply )
    }
}

create_pod() { # $1=name $2=gpu数
    # kubectl 1.33 拒绝 --overrides 的单引号 JSON：改用 YAML 文件
    mkdir -p "$TMP"
    local pod_yaml="$TMP/$1.yaml"
    KEY="$KEY" NAME="$1" GPU="$2" POD_YAML="$pod_yaml" python3 -c "
import os, yaml
manifest = {
    'apiVersion': 'v1', 'kind': 'Pod',
    'metadata': {'name': os.environ['NAME']},
    'spec': {
        'restartPolicy': 'Never',
        'containers': [{
            'name': os.environ['NAME'],
            'image': 'registry.k8s.io/pause:3.10',
            'resources': {
                'requests': {os.environ['KEY']: int(os.environ['GPU'])},
                'limits': {os.environ['KEY']: int(os.environ['GPU'])},
            },
        }],
        'nodeSelector': {'kubernetes.io/os': 'linux'},
    },
}
open(os.environ['POD_YAML'], 'w').write(yaml.safe_dump(manifest, sort_keys=False))
"
    "$KUBECTL" apply -f "$pod_yaml" >/dev/null 2>&1
}

do_observe() {
    step "observe" "对比实验：恰好满足（1 卡）vs 超卖（8 卡 > 容量 4）"
    echo "[看什么] 恰好满足的 Pod Running；超卖的 Pod 卡在 Pending，"
    echo "         describe 的 FailedScheduling 事件会写明原因——这是排障第一现场"

    "$KUBECTL" delete pod gpu-fit gpu-oversold --ignore-not-found --now >/dev/null 2>&1 || true
    create_pod gpu-fit 1
    create_pod gpu-oversold 8
    sleep 3

    echo
    printf "%-14s %-10s %s\n" "POD" "PHASE" "节点"
    for p in gpu-fit gpu-oversold; do
        phase=$("$KUBECTL" get pod "$p" -o jsonpath='{.status.phase}' 2>/dev/null)
        node=$("$KUBECTL" get pod "$p" -o jsonpath='{.spec.nodeName}' 2>/dev/null)
        printf "%-14s %-10s %s\n" "$p" "$phase" "$node"
    done

    echo
    echo "[归因] 超卖 Pod 的调度失败事件："
    "$KUBECTL" describe pod gpu-oversold 2>/dev/null | grep -A2 "FailedScheduling" | head -4

    echo
    echo "[解读] 容量 4 卡：1 卡请求被满足（Running），8 卡请求超过全部容量"
    echo "       → 调度器过滤掉所有节点 → Pending。生产排障第一件事就是看这个事件。"
}

do_clean() {
    step "clean" "删除实验 Pod"
    "$KUBECTL" delete pod gpu-fit gpu-oversold --ignore-not-found --now >/dev/null 2>&1 || true
    echo "已清理（集群保留，实验 09 复用）。"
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

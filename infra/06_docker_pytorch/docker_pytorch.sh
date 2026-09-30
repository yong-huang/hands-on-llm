#!/usr/bin/env bash
# =============================================================================
# 06 · Docker 容器化训练 —— 构建镜像、容器内完成一轮训练
#
# Mac 结构性限制：Docker VM 无 GPU 直传，原清单的 --gpus all 在本机不可用；
# 本实验用 CPU 镜像完成同一套流程，GPU 直传差异在 README 对照。
#
# 用法：./docker_pytorch.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验 docker daemon 在线
#   observe 构建镜像 → 容器内训练 → 验收（loss 下降 + 准确率 > 随机）
#   clean   删除镜像
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
IMAGE="ai-infra-train:latest"

do_apply() {
    step "apply" "校验 docker daemon 在线"
    docker info --format 'Server {{.ServerVersion}} | OS/OSType {{.OSType}}/{{.Architecture}}' 2>/dev/null \
        || { echo "错误：docker 未运行（open -a Docker Desktop）" >&2; exit 1; }
    echo "提示：Mac 的 Docker VM 无 GPU 直传——--gpus all 在本机不可用（README 对照）"
}

do_observe() {
    step "observe" "构建训练镜像（首次拉基础镜像 + 装 torch，约 3~5 分钟）"
    # -q 只显示结果；失败时重跑完整日志再退出，否则 pip 报错被吞掉无从排查
    docker build -q -t "$IMAGE" . > /dev/null || {
        echo "构建失败，显示完整日志："
        docker build --progress=plain -t "$IMAGE" . || exit 1
    }
    echo "镜像就绪：$IMAGE"

    step "observe" "容器内训练（3 epochs）"
    echo "[看什么] device=cpu（Mac 结构性限制）；loss 逐 epoch 下降；train acc > 10%"
    docker run --rm "$IMAGE"
}

do_clean() {
    step "clean" "删除镜像"
    docker rmi "$IMAGE" 2>/dev/null || true
    echo "已删除 $IMAGE"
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

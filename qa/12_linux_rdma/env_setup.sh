#!/usr/bin/env bash
# =============================================================================
# 12 · Linux 容器环境 —— 模拟"测试对象在 Linux 服务器上"的另一半世界
#
# Mac 上能跑逻辑（rdma_sim / loggen / logcheck），但容器里的行为（glibc 版本、OOM killer、
# /proc 采样、rdma-core 是否存在）只有 Linux 才知道。起一个 Ubuntu 24.04 容器把这套工具跑一遍。
#
# 用法：./env_setup.sh [apply|check|clean|all]   （默认 all）
#   apply  确认 Docker 可用，拉 ubuntu:24.04（已拉秒级跳过）
#   check  容器里跑：python 版本、/proc/meminfo 与 RSS 采样、rdma-core 缺席时的报错路径
#   clean  删演练容器
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

CONTAINER=qa-ubuntu2404
IMG=ubuntu:24.04

step() { echo; echo "=====> [$1] $2"; }

do_apply() {
    step "apply" "确认 Docker 可用并准备 ${IMG}"
    docker info --format '引擎 {{.ServerVersion}}（{{.OperatingSystem}}）' >/dev/null
    docker image inspect "$IMG" >/dev/null 2>&1 || docker pull "$IMG"
}

do_check() {
    step "check" "容器里验环境与观测手段"
    echo "[看什么] Linux 容器里的 python 是另一个世界：ps/proc 的行为、rdma-core 的缺席报错"
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    docker run --name "$CONTAINER" "$IMG" bash -c '
      echo "== 系统："; uname -m; head -2 /etc/os-release
      echo "== python3：" ; command -v python3 || echo "基镜像不带 python3 —— CI 容器必须自带依赖，这是环境差异的第一课"
      echo "== /proc/meminfo（前 3 行）："; head -3 /proc/meminfo
      echo "== rdma-core（libibverbs 数量，真机应为 ≥1）："; (ldconfig -p 2>/dev/null | grep -c libibverbs) || true
      echo "== ps 采样（1 号进程）："; ps -o pid,rss,comm -p 1
    ' 2>&1 || true
    # 把宿主机算出来的结论与容器里跑的结论对照（宿主机侧的纯逻辑工具）
    step "check" "宿主机侧：rdma_sim + loggen + logcheck"
    local env_py
    env_py="${PY:-$HOME/venvs/llmlab/bin/python}"
    PYTHONPATH="$PWD" "$env_py" -c "
import rdma_sim as rs
dev = rs.RdmaDevice(); a, b = dev.create_qp(), dev.create_qp()
for qp in (a, b): qp.modify(rs.QpState.INIT); qp.modify(rs.QpState.RTR); qp.modify(rs.QpState.RTS)
mr = dev.reg_mr(64); dev.bind_remote(a, mr)
print('模拟器冒烟：', rs.rdma_write(a, mr, b'RDMA', mr.rkey, mr.base_va).status, bytes(mr.buf[:4]))"
    mkdir -p tmp
    PYTHONPATH="$PWD" "$env_py" loggen.py --requests 400 --out tmp/serving.log
    PYTHONPATH="$PWD" "$env_py" logcheck.py tmp/serving.log
}

do_clean() {
    step "clean" "删除演练容器"
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    echo "已删除 ${CONTAINER}"
}

main() {
    local target="${1:-all}"
    case "${target}" in
        apply) do_apply ;;
        check) do_check ;;
        clean) do_clean ;;
        all)   do_apply; do_check ;;
        *)     echo "用法：$0 [apply|check|clean|all]" >&2; exit 2 ;;
    esac
}

main "$@"

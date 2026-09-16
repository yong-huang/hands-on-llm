#!/usr/bin/env bash
# =============================================================================
# 07 · Ollama 打包发布 —— 把"我的模型"变成一个模型名
#
# 用法：./ollama_package.sh [apply|observe|clean|all]   （默认 all）
#   apply   校验实验 06 的 Q4_K_M 产物 + ollama 服务在线
#   observe ollama create → 对话验证 → 与 raw GGUF 跑法对比（SYSTEM/模板/参数）
#   clean   ollama rm 我的模型
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ../../scripts/load_resources.sh

step() { echo; echo "=====> [$1] $2"; }
MODEL_NAME="godot-helper"
GGUF="../06_export_gguf/export/my-model-Q4_K_M.gguf"

do_apply() {
    step "apply" "校验前置：实验 06 的 Q4_K_M + ollama 在线"
    [[ -f "$GGUF" ]] || { echo "错误：缺 ${GGUF}（先跑 ../06_export_gguf/export_gguf.sh）" >&2; exit 1; }
    echo "✓ 权重：$(du -h "$GGUF" | cut -f1)"
    ollama list >/dev/null 2>&1 || { echo "错误：ollama 未运行（brew services start ollama）" >&2; exit 1; }
    echo "✓ ollama 在线（$(ollama --version 2>&1)）"

    # 生成实际使用的 Modelfile：FROM 必须是绝对路径
    # （ollama 0.34 对相对路径报 invalid model name）；模板见 Modelfile.template
    GGUF_ABS="$(cd "$(dirname "$GGUF")" && pwd)/$(basename "$GGUF")"
    sed "s|FROM .*|FROM $GGUF_ABS|" Modelfile.template > Modelfile
    echo "✓ Modelfile 已生成（FROM 指向 ${GGUF_ABS}）"
}

do_observe() {
    step "observe" "第一幕：ollama create —— Modelfile 打包"
    ollama create "$MODEL_NAME" -f Modelfile 2>&1 | tail -2
    ollama list | grep -E "NAME|${MODEL_NAME}" || true
    echo
    echo "[看什么] ollama show --modelfile：FROM/SYSTEM/模板被固化进了模型定义"
    ollama show "$MODEL_NAME" --modelfile 2>/dev/null | grep -E "^(SYSTEM|PARAMETER)" | head -3 || true

    step "observe" "第二幕：对话验证（自带 SYSTEM 人设，无需再传）"
    # 原版 Qwen3 即便 --think=false 也可能漏出思考尾巴与 </think> 标签：
    # 展示层只保留最后一个 </think> 之后的正文
    local raw; raw=$(mktemp)
    # 验证题取训练分布内的基础题：本幕验证的是「打包」，不是模型能力上限
    # （能力边界见实验 04 的评估报告）
    ollama run "$MODEL_NAME" --think=false --verbose \
        "GDScript 里怎么声明一个带类型的变量？" > "$raw" 2>&1 || true
    LC_ALL=C sed 's/\x1b\[[0-9;?]*[a-zA-Z]//g' "$raw" \
        | awk '/<\/think>/{s=NR+1} {a[NR]=$0} END{for(i=(s?s:1);i<=NR;i++) print a[i]}' \
        | sed -E 's|</?think>||g' | grep -vE "^[[:space:]]*$" | tail -14

    step "observe" "第三幕：与 raw GGUF 跑法对比"
    echo "raw 跑法（llama-server + Q4_K_M，无 Modelfile）："
    echo "  - 每次请求都要客户端带 system prompt（实验 06 的 verify 不带 → 模型回答风格不受控）"
    echo "  - 参数（temperature/num_ctx）由每次请求决定"
    echo "Modelfile 打包后："
    echo "  - SYSTEM 人设、temperature、num_ctx 固化进模型定义（本卡上方 ollama show 输出）"
    echo "  - 分发语义 = 一个模型名：ollama run ${MODEL_NAME} 即得领域助手"
    echo "  - 权重完全相同，差异全在\"默认请求模板与参数\"——这就是打包的价值"
}

do_clean() {
    step "clean" "删除打包模型（权重文件保留）"
    ollama rm "$MODEL_NAME" 2>/dev/null || true
    echo "已删除 ${MODEL_NAME}。权重 GGUF 保留在 ../06_export_gguf/export/。"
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

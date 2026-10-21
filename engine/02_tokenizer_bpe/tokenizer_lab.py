"""实验 02 主程序：自训 BPE + Qwen 薄封装的三项验收与报告。

验收（docs/llm_engine_dev.md 项目 2）：
  ① 自训 BPE 在 ~1MB 中文语料训练后，全语料 encode→decode 逐字节还原；
  ② 薄封装对 100 条中英混文本的 id 序列与 AutoTokenizer 直调完全一致；
  ③ chat template 拼串与 apply_chat_template 逐字符一致（6 例矩阵）。

用法：
  python tokenizer_lab.py <模型目录> --artifacts <目录> --out <报告.md> [--quick]
  --quick：跳过训练与全量校验，从已存合并表做 10 条抽查（observe 用）。
退出码 0 = 三验收全过；非 0 = 有断言失败。
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

from minivll.tokenizer import MiniBPE, QwenTokenizer

# ---- 中文语料词库（合成语料用；固定种子保证跨机器逐字节一致） -------------------
WORDS = (
    "模型 推理 训练 数据 网络 学习 系统 引擎 内存 缓存 采样 权重 张量 分词 词表 "
    "服务 用户 请求 响应 延迟 吞吐 优化 压缩 量化 精度 实验 结果 报告 脚本 环境 "
    "依赖 版本 接口 协议 字符 编码 解码 字节 数组 矩阵 计算 并行 调度 队列 批处理 "
    "长度 上下文 历史 会话 消息 提示 回答 生成 文本 语言 中文 英文 标点 符号 数字 "
    "混合 测试 验证 断言 一致 完全 成功 失败 错误 警告 信息 日志 文件 目录 路径 "
    "存储 读取 写入 更新 删除 查询 搜索 匹配 替换 合并 拆分 排序 过滤 统计 分析 "
    "比较 对比 相同 不同 增加 减少 提升 下降 稳定 漂移 波动 平滑 收敛 迭代 循环 "
    "递归 分支 条件 逻辑 规则 策略 方法 方案 步骤 流程 结构 层次 组件 模块 库 "
    "工具 框架 平台 机器 芯片 处理器 操作 内核 驱动 补丁 升级 下载 上传 安装 配置 "
    "初始化 启动 停止 重启 部署 运行 调试 监控 告警 指标 图表 曲线 标签 标题 正文 "
    "摘要 概述 细节 说明 注释 文档 教程 指南 手册 参考 链接 资源 素材 图片 表格 "
    "列表 内容 格式 样式 风格 布局 尺寸 位置 边距 颜色 主题 模式 状态 属性 参数 "
    "选项 设置 默认 自定义 全局 局部 内部 外部 公开 私有 继承 实现 抽象 具体 实例 "
    "对象 类 函数 变量 常量 类型 值 引用 指针 地址 空间 偏移 对齐 边界 溢出 截断 "
    "填充 加密 解密 签名 授权 认证 安全 权限 控制 访问 管理 维护 支持 兼容 迁移 "
    "回退 恢复 备份 快照 镜像 容器 虚拟 集群 节点 代理 网关 路由 转发 负载 均衡 "
    "超时 重试 熔断 限流 降级 隔离 治理 观测 埋点 采样率 分位数 置信度 方差 偏差"
).split()

EN = ("model tensor tokenizer attention cache batch scheduler engine kernel memory "
      "latency throughput quantization speculative decoding sampling temperature greedy "
      "byte level pair merge vocab special token system user assistant prompt response "
      "stream chunk block table prefix shared copy write read queue pool manager").split()


def gen_corpus(target_bytes: int = 1_048_576, seed: int = 42) -> str:
    """确定性合成中文为主、夹英文与数字的语料（离线可复现，README 有诚实说明）。"""
    rng = random.Random(seed)
    parts: list[str] = []
    size = 0
    while size < target_bytes:
        r = rng.random()
        if r < 0.70:      # 中文句：词间偶夹逗号，句号收尾
            n = rng.randint(6, 14)
            ws = [rng.choice(WORDS) for _ in range(n)]
            s = ws[0]
            for w in ws[1:]:
                s += ("，" if rng.random() < 0.2 else "") + w
            s += rng.choice("。！？；")
        elif r < 0.90:    # 英文句
            n = rng.randint(6, 12)
            s = " ".join(rng.choice(EN) for _ in range(n)) + "."
        else:             # 数字/混合行
            s = f"step={rng.randint(0, 9999)} loss={rng.random():.4f} acc={rng.random():.3f}"
        parts.append(s)
        size += len(s.encode("utf-8"))
    return "\n".join(parts)


MIXED_100_SEED_TEXTS = [
    "解释一下 KV cache 为什么能加速自回归生成。",
    "The scheduler batches prefill and decode steps together.",
    "block_size=16 时 1K 上下文需要多少物理块？",
    "temperature=0 与 greedy 解码等价吗？请说明理由。",
    "为什么 tied embedding 会省一个词表的参数量？",
    "vLLM 的 PagedAttention 解决了什么问题？",
    " throughput 与 TTFT 通常是负相关的，解释 trade-off。",
    "Qwen3-0.6B 有 28 层，head_dim=128，GQA 8 组 KV。",
    "采样链的顺序：penalty → temperature → top-k → top-p。",
    "bf16 指数位与 fp32 同宽，所以不容易溢出成 NaN。",
]


def gen_mixed_100(seed: int = 7) -> list[str]:
    """100 条中英混文本：10 条手写种子 + 90 条确定性合成。"""
    rng = random.Random(seed)
    out = list(MIXED_100_SEED_TEXTS)
    while len(out) < 100:
        r = rng.random()
        if r < 0.5:
            s = f"{rng.choice(WORDS)}和{rng.choice(WORDS)}的区别是什么？（{len(out)}）"
        elif r < 0.8:
            s = f"The {rng.choice(EN)} uses {rng.randint(2, 64)} blocks [case {len(out)}]."
        else:
            s = f"{rng.choice(WORDS)}{rng.choice(WORDS)} = {rng.randint(0, 100)} @ v{rng.randint(1, 9)}"
        out.append(s)
    return out


CHAT_MATRIX = [
    # (名字, messages, add_generation_prompt, enable_thinking)
    ("单轮 user", [{"role": "user", "content": "你好"}], False, True),
    ("system+user", [{"role": "system", "content": "你是助手"},
                     {"role": "user", "content": "介绍自己"}], False, True),
    ("多轮对话", [{"role": "system", "content": "你是助手"},
                  {"role": "user", "content": "介绍自己"},
                  {"role": "assistant", "content": "好的"},
                  {"role": "user", "content": "继续"}], False, True),
    ("生成提示", [{"role": "user", "content": "你好"}], True, True),
    ("关闭思考", [{"role": "user", "content": "你好"}], True, False),
    ("多轮+生成提示", [{"role": "system", "content": "你是助手"},
                      {"role": "user", "content": "介绍自己"},
                      {"role": "assistant", "content": "好的"},
                      {"role": "user", "content": "继续"}], True, True),
]


def top_merges_table(bpe: MiniBPE, n: int = 12) -> str:
    rows = ["| 顺序 | 新 id | 合并来源 | token 字节 | 可读形式 |", "|---:|---:|:---|:---|:---|"]
    for rank, new_id in enumerate(sorted(bpe.merges)[:n], 1):
        a, b = bpe.merges[new_id]
        raw = bpe.vocab[new_id]
        try:
            shown = raw.decode("utf-8")
        except UnicodeDecodeError:
            shown = "（跨字节，未对齐字符）"
        rows.append(f"| {rank} | {new_id} | `{a}+{b}` | `{raw!r}` | {shown or '␀'} |")
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    art = Path(args.artifacts)
    art.mkdir(parents=True, exist_ok=True)
    L: list[str] = ["# engine 02 · Tokenizer 实验报告（自训 BPE + Qwen 薄封装）\n"]
    ok_all = True

    # ============ 验收 ①：自训 BPE 全语料 roundtrip ============
    if args.quick:
        bpe = MiniBPE()
        bpe.load(art / "bpe_merges.json")
        corpus = gen_corpus()
        sample_ok = all(bpe.decode(bpe.encode(s)) == s.encode("utf-8")
                        for s in corpus.split("\n")[:10])
        L += ["## 验收 ①（quick 抽查）：自训 BPE roundtrip", "",
              f"- 从合并表重建（{len(bpe.merges)} 条规则），抽样 10 行逐字节还原："
              f"{'✅ 全部一致' if sample_ok else '❌ 不一致'}\n"]
        ok_all &= sample_ok
    else:
        t0 = time.perf_counter()
        corpus = gen_corpus()
        gen_s = time.perf_counter() - t0
        n_bytes = len(corpus.encode("utf-8"))
        bpe = MiniBPE()
        t0 = time.perf_counter()
        bpe.train(corpus, vocab_size=512)
        train_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        ids = bpe.encode(corpus)
        enc_s = time.perf_counter() - t0
        restored = bpe.decode(ids)
        roundtrip_ok = restored == corpus.encode("utf-8")
        ok_all &= roundtrip_ok
        bpe.save(art / "bpe_merges.json")
        (art / "corpus_sample.txt").write_text(corpus[:600], encoding="utf-8")

        chars = len(corpus)
        L += ["## 验收 ①：自训 BPE 全语料 roundtrip", "",
              f"- 语料：确定性合成（seed=42），{chars:,} 字符 / {n_bytes:,} utf-8 字节"
              f"（生成 {gen_s:.2f}s）",
              f"- 训练：vocab 512 → {len(bpe.merges)} 条合并规则，耗时 {train_s:.1f}s"
              f"（numpy 向量化，纯 Python 预计百倍慢）",
              f"- 编码全语料：{len(ids):,} token，耗时 {enc_s:.1f}s"
              f"（重放 {len(bpe.merges)} 条规则）",
              f"- 压缩：{n_bytes / len(ids):.2f} 字节/token（无合并基线 = 1.00）；"
              f"{len(ids) / chars:.2f} token/字符",
              f"- roundtrip：{'✅ 逐字节还原一致' if roundtrip_ok else '❌ 还原不一致'}\n",
              "### 学到的前 12 条合并（按学习顺序，即优先级）", "",
              top_merges_table(bpe), ""]

    # ============ 验收 ②：薄封装 vs AutoTokenizer ============
    qt = QwenTokenizer(args.model_dir)
    texts = gen_mixed_100() if not args.quick else gen_mixed_100()[:10]
    mism = [i for i, s in enumerate(texts)
            if qt.encode(s) != qt.tok(s, add_special_tokens=False)["input_ids"]]
    enc_ok = not mism
    ok_all &= enc_ok
    dec_ok = all(qt.decode(qt.encode(s)) == s for s in texts)
    ok_all &= dec_ok
    L += ["## 验收 ②：薄封装 vs AutoTokenizer 直调", "",
          f"- {len(texts)} 条中英混文本 id 序列：{'✅ 100% 一致' if enc_ok else f'❌ {len(mism)} 条不一致'}"
          f"（不一致样例：{mism[:3]}）",
          f"- decode(encode(x)) == x：{'✅ 全部成立' if dec_ok else '❌ 存在失败'}",
          f"- 词表账本：config.vocab_size=151936（embedding 行数，对齐填充）；"
          f"len(tokenizer)={qt.vocab_size:,}（实际词条）；差值 "
          f"{151936 - qt.vocab_size} 即填充额度",
          f"- ChatML 特殊 token：`<|im_start|>`={qt.im_start_id}，"
          f"`<|im_end|>`={qt.im_end_id}（eos）\n"]

    # ============ 验收 ③：chat template 拼串逐字符一致 ============
    rows = ["| 案例 | 拼串 vs 模板 |", "|:---|:---|"]
    tpl_ok = True
    for name, msgs, gen, think in CHAT_MATRIX:
        mine = QwenTokenizer.build_chat_text(msgs, add_generation_prompt=gen,
                                             enable_thinking=think)
        theirs = qt.apply_chat(msgs, add_generation_prompt=gen, enable_thinking=think)
        same = mine == theirs
        tpl_ok &= same
        rows.append(f"| {name} | {'✅ 逐字符一致' if same else '❌ 不一致'} |")
        if not same:
            rows.append(f"  - 拼串：`{mine!r}`\n  - 模板：`{theirs!r}`")
    ok_all &= tpl_ok
    L += ["## 验收 ③：chat template 拼串 vs apply_chat_template", "", *rows,
          "", f"结论：{'✅ 6/6 逐字符一致' if tpl_ok else '❌ 存在不一致'}"
          "（build_chat_text 覆盖 ChatML 常规路径；工具调用等模板分支不在引擎最小实现内）"]

    report = "\n".join(L) + "\n"
    Path(args.out).write_text(report, encoding="utf-8")
    print(report)
    print(f"[tokenizer_lab] 报告已写入 {args.out}")
    print(f"[tokenizer_lab] {'✅ 三验收全过' if ok_all else '❌ 有验收失败'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())

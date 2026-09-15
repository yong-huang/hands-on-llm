#!/usr/bin/env python
"""demo_tokenizer.py — 中英文分词对照：token ≠ 字，也 ≠ 词。

用法：python demo_tokenizer.py <模型目录（要 tokenizer.json）>
看点：同一句话中文切出的 token 数远多于英文 → 这就是中文 prompt 更贵、
prefill 更慢的根本原因（按 token 计费/计算，不按字）。
"""
import sys

from transformers import AutoTokenizer

CASES = [
    "大语言模型推理",
    "Large language model inference",
    "Tokenization isn't trivial.",
    "2026年9月，股价涨了12.5%",
    "🚀 人工智能",
]


def main() -> None:
    tok = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
    print(f"[0] 词表大小：{len(tok):,}（Qwen3 家族 151k 级，token 覆盖中/英/代码/表情）")
    print(f"    特殊 token：eos={tok.eos_token!r}({tok.eos_token_id}) "
          f"pad={tok.pad_token!r}  ← decode 循环见到 eos 就停\n")

    total_cn, total_en = 0, 0
    print("[1] 逐例对照：文本 → token 串（┃ 标出切分边界）")
    for text in CASES:
        ids = tok.encode(text)
        # 用 decode 显示每个 token 的真实字符（convert_ids_to_tokens 会显示
        # byte-level BPE 的字节转义形式，如 「大」→ å¤§，不适合阅读）
        toks = [tok.decode([i]) for i in ids]
        marks = "┃".join(t.replace(" ", "␣") for t in toks)
        ratio = len(text) / len(ids)
        tag = f"{len(text)} 字符 → {len(ids)} token（{ratio:.1f} 字符/token）"
        print(f"    {text!r}")
        print(f"      {marks}")
        print(f"      {tag}\n")
        if any("\u4e00" <= ch <= "\u9fff" for ch in text):
            total_cn += len(ids)
        elif text.isascii():
            total_en += len(ids)

    print("[2] 对比结论（验证：上面的 字符/token 比值）")
    print("    英文常用词多半 1 token 1 词；中文约 1~2 字被切成 1 token，")
    print("    数字/标点/生僻词切得更碎 → 同样内容中文 token 数普遍更多。")
    print("    （底层是 byte-level BPE：每个 token 是一串 UTF-8 字节，")
    print("      所以「字」很少单独成 token，生僻字还要拆成 3 字节。）")

    print("\n[3] 往返一致性：decode(encode(x)) == x")
    for text in CASES:
        assert tok.decode(tok.encode(text)) == text, text
    print("    全部 5 例通过——encode/decode 是严格互逆（token 串仅是显示形式）")


if __name__ == "__main__":
    main()

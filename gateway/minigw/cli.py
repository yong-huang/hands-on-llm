"""minigw key 管理 CLI（gateway 实验 04）。

用法::

    python -m minigw.cli --db keys.db create --name ci --models qwen-mini --days 30
    python -m minigw.cli --db keys.db list
    python -m minigw.cli --db keys.db disable --key gw-xxxx
    python -m minigw.cli --db keys.db rotate --key gw-xxxx
"""
from __future__ import annotations

import argparse

from .auth import KeyStore


def main() -> None:
    parser = argparse.ArgumentParser(description="minigw 虚拟 key 管理")
    parser.add_argument("--db", required=True, help="keys.db 路径")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_create = sub.add_parser("create", help="创建 key（明文只打印这一次）")
    p_create.add_argument("--name", required=True)
    p_create.add_argument("--models", default="*",
                          help="逗号分隔的模型白名单，* 不限")
    p_create.add_argument("--days", type=float, default=None,
                          help="有效天数；负数可造已过期 key（测试用）")
    p_create.add_argument("--rpm", type=float, default=None,
                          help="每分钟请求配额（实验 09 限流）")
    p_create.add_argument("--tpm", type=float, default=None,
                          help="每分钟 token 配额（实验 09 限流）")
    p_create.add_argument("--budget", type=float, default=None,
                          help="日预算（美元，实验 13 计价）")

    sub.add_parser("list", help="列出 key（只显示哈希前 8 位）")

    p_dis = sub.add_parser("disable", help="禁用 key")
    p_dis.add_argument("--key", required=True)

    p_rot = sub.add_parser("rotate", help="轮换：旧 key 立即失效，打印新 key")
    p_rot.add_argument("--key", required=True)

    args = parser.parse_args()
    store = KeyStore(args.db)

    if args.cmd == "create":
        models = [m.strip() for m in args.models.split(",")]
        key = store.create(args.name, models, args.days, args.rpm, args.tpm,
                           args.budget)
        print(key)
    elif args.cmd == "list":
        for row in store.list_keys():
            status = "disabled" if row["disabled"] else (
                "expired" if row["expired"] else "active")
            print(f"{row['key_prefix']}…  {row['name']:<10} models={row['models']:<14} {status}")
    elif args.cmd == "disable":
        print("disabled" if store.disable(args.key) else "key not found")
    elif args.cmd == "rotate":
        new = store.rotate(args.key)
        if new is None:
            print("key not found")
        else:
            print(new)


if __name__ == "__main__":
    main()

"""leaky_server.py — 每个请求「泄漏」1 MB 的假推理服务（项目 08 的泄漏检出用）。

直接运行：python -m framework.leaky_server [--port 8098] [--leak-mb 1.0] [--ttft-ms 100] [--itl-ms 200]。
它就是 mock_server 加上 --leak-mb：每个请求往一个全局列表里追加一块字节数组且永不释放。
"""
from __future__ import annotations

import sys

from framework import mock_server


def main() -> None:
    sys.argv = [sys.argv[0], "--port", "8098", "--leak-mb", "1.0", "--ttft-ms", "100", "--itl-ms", "200", *sys.argv[1:]]
    mock_server.main()


if __name__ == "__main__":
    main()

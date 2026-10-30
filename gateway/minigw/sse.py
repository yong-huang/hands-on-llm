"""SSE（Server-Sent Events）解析器雏形——minigw 全系列共用的流式底座。

协议要点（WHATWG HTML Standard § server-sent-events）：
- 事件之间以空行分隔（``\\n\\n``；``\\r\\n\\r\\n`` 同义）；
- 字段行格式 ``field: value``，冒号后的第一个空格会被剥掉；
- 同一事件内多条 ``data:`` 行用 \\n 连接成最终 data；
- 以冒号开头的行是注释（心跳 ``: ping`` 就是一行注释，实验 25 会用到）；
- 本类只管协议不管语义：``data: [DONE]`` 是 OpenAI 的事实标准收尾，
  由调用方自行判断。
"""
from __future__ import annotations

import codecs


class SSEDecoder:
    """把任意切分的字节流喂进来，吐出完整事件列表。

    字节入口做增量 UTF-8 解码：chunk 可能把一个多字节字符（如汉字的 3 字节）
    切成两半，incremental decoder 会 hold 住半截字节等下一块——与
    engine 实验 15 引擎侧的「稳定前缀」策略同源，只是位置换到了客户端。
    """

    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")()
        self._buf = ""

    def feed(self, chunk: bytes) -> list[dict]:
        """喂一个网络字节块，返回其中凑齐的完整事件（可能 0 个或多个）。"""
        self._buf += self._dec.decode(chunk)
        return self._drain()

    def flush(self) -> list[dict]:
        """流结束时调用：冲出 UTF-8 残余字节与最后一个未以空行收尾的事件。"""
        self._buf += self._dec.decode(b"", True)
        events = self._drain()
        tail = self._parse(self._buf) if self._buf.strip() else None
        self._buf = ""
        if tail is not None:
            events.append(tail)
        return events

    # ---- 内部 ---------------------------------------------------------------

    def _drain(self) -> list[dict]:
        events: list[dict] = []
        while "\n\n" in self._buf:
            raw, self._buf = self._buf.split("\n\n", 1)
            event = self._parse(raw)
            if event is not None:
                events.append(event)
        return events

    @staticmethod
    def _parse(raw: str) -> dict | None:
        raw = raw.replace("\r\n", "\n").replace("\r", "\n")
        data_lines: list[str] = []
        event_name = "message"
        msg_id = ""
        for line in raw.split("\n"):
            if not line or line.startswith(":"):
                continue  # 空行已被切分用掉；冒号开头是注释行
            field, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
            if field == "data":
                data_lines.append(value)
            elif field == "event":
                event_name = value
            elif field == "id":
                msg_id = value
            # retry 等字段本实验用不到，忽略
        if not data_lines:
            return None
        out = {"event": event_name, "data": "\n".join(data_lines)}
        if msg_id:
            out["id"] = msg_id
        return out

#!/usr/bin/env python3
"""Клиент официального SDK (mcp 2.x, класс Client) против сервера курса: проверка совместимости в обе стороны.

    python3.12 sdk_client_check.py                      сервер kg_server.py (стандартная библиотека) по stdio
    python3.12 sdk_client_check.py --server sdk         сервер kg_server_sdk.py по stdio
    python3.12 sdk_client_check.py --url URL            сервер по потоковому HTTP

Печатает выбранную версию протокола, имена инструментов, ресурсы и результат одного вызова search.
"""
import argparse
import asyncio
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


async def main(a):
    from mcp import Client, StdioServerParameters
    if a.url:
        target = a.url
    else:
        script = "kg_server_sdk.py" if a.server == "sdk" else "kg_server.py"
        py = sys.executable if a.server == "sdk" else (a.python or "python3")
        target = StdioServerParameters(command=py, args=[os.path.join(HERE, script)], cwd=HERE)
    async with Client(target, read_timeout_seconds=120) as c:
        tools = await c.list_tools()
        print("инструменты:", ", ".join(t.name for t in tools.tools))
        res = await c.list_resources()
        print("ресурсы:", ", ".join(r.uri for r in res.resources))
        r = await c.call_tool("search", {"query": "срок рецензирования", "k": 2})
        print("isError:", r.is_error)
        print("structuredContent:", json.dumps(r.structured_content, ensure_ascii=False)[:200])
        info = {k: getattr(c, k) for k in ("protocol_version", "server_info") if hasattr(c, k)}
        print("подключение:", {k: str(v)[:80] for k, v in info.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", choices=["stdlib", "sdk"], default="stdlib")
    ap.add_argument("--python", help="интерпретатор для kg_server.py, по умолчанию python3")
    ap.add_argument("--url")
    asyncio.run(main(ap.parse_args()))

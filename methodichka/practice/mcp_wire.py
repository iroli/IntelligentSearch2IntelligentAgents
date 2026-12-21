"""Изолированная проверка двух способов передачи сообщений. Дополнительно --sdk с mcp==2.3.0."""
import argparse
import asyncio
import contextlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

from mcp_editor import LEGACY, MODERN, META, http_server, encode
from mcp_host import message, meta, extract

SCRIPT = Path(__file__).resolve().with_name("mcp_editor.py")
QUESTION = "срок рецензирования"
METHOD = "tools/call"


def old_start():
    return {"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": LEGACY, "capabilities": {},
                       "clientInfo": {"name": "reader", "version": "1.0"}}}


def notice():
    return {"jsonrpc": "2.0", "method": "notifications/initialized"}


def old_list():
    return {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}


def search():
    return message(3, METHOD, name="search", arguments={"query": QUESTION, "k": 2})


def payload(msg):
    res = extract(msg, search())
    hits = res["structuredContent"]["hits"]
    assert json.loads(res["content"][0]["text"])["hits"] == hits
    assert hits[0]["id"] == "R66"
    return hits


def lines():
    def send(messages):
        data = b"".join(encode(msg) + b"\n" for msg in messages)
        proc = subprocess.run([sys.executable, "-BS", str(SCRIPT)], input=data, timeout=10,
                              stdout=subprocess.PIPE, check=True, env={"PYTHONIOENCODING": "utf-8"})
        return [json.loads(line) for line in proc.stdout.splitlines()]

    handshake, table = send([old_start(), notice(), old_list()])
    assert handshake["result"]["protocolVersion"] == LEGACY and "resultType" not in table["result"]
    find, shown, out = send([message(1, "server/discover"), message(2, "tools/list"), search()])
    assert find["result"]["supportedVersions"] == [MODERN, LEGACY]
    assert table["result"]["tools"] == shown["result"]["tools"]
    return payload(out)


@contextlib.contextmanager
def running():
    with http_server() as server:
        thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join(10)
            assert not thread.is_alive()


def local_http(port):
    def send(msg, old=False, session=None, **override):
        h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if not old:
            h.update({"Mcp-Method": msg["method"], "MCP-Protocol-Version": MODERN})
            if msg["method"] == METHOD:
                h["Mcp-Name"] = msg["params"]["name"]
        if session:
            h.update({"Mcp-Session-Id": session, "MCP-Protocol-Version": LEGACY})
        h.update(override)
        with contextlib.closing(HTTPConnection("127.0.0.1", port, timeout=5)) as connection:
            connection.request("POST", "/mcp", encode(msg), h)
            r = connection.getresponse()
            data = r.read()
            return r.status, (json.loads(data) if data else {}), r.getheader("Mcp-Session-Id")

    status, result, key = send(old_start(), old=True)
    assert status == 200 and key and result["result"]["protocolVersion"] == LEGACY
    assert send(notice(), old=True, session=key)[0] == 202
    status, result, _ = send(old_list(), old=True, session=key)
    assert status == 200 and len(result["result"]["tools"]) == 5
    assert send(search(), Origin="http://example.invalid")[0] == 403
    status, result, _ = send(search(), **{"Mcp-Name": "get_record"})
    assert status == 400 and result["error"]["code"] == -32020
    unsupported = message(4, "server/discover", _meta=meta("2001-01-01"))
    status, result, _ = send(unsupported, **{"MCP-Protocol-Version": "2001-01-01"})
    assert status == 400 and result["error"]["code"] == -32022
    status, result, _ = send(message(5, "unknown"))
    assert status == 404 and result["error"]["code"] == -32601 and result["id"] == 5
    status, result, _ = send(message(6, "tools/call", name="unknown", arguments={}))
    assert status == 200 and result["error"]["code"] == -32602 and result["id"] == 6
    status, result, _ = send(message(7, "tools/call", name="search", arguments={"query": "срок", "k": 100}))
    assert status == 200 and result["result"]["isError"] and result["id"] == 7
    print("Неизвестный метод 404 и −32601, инструмент 200 и −32602, значение k при 200 дало isError.")
    status, result, _ = send(search())
    assert status == 200
    return payload(result)


async def sdk(address, reference):
    from mcp import Client, StdioServerParameters
    child = StdioServerParameters(command=sys.executable, args=["-BS", str(SCRIPT)])
    for connection in [child, address]:
        async with Client(connection, read_timeout_seconds=10) as c:
            tools = await c.list_tools()
            assert len(tools.tools) == 5
            resources = await c.list_resources()
            assert len(resources.resources) == 1
            reply = await c.call_tool("search", {"query": QUESTION, "k": 2})
            assert not reply.is_error and reply.structured_content["hits"] == reference
            print("MCP Python SDK", c.protocol_version, "stdio" if connection is child else "HTTP")


def test(use_sdk=False):
    with running() as port:
        reference = lines()
        assert local_http(port) == reference
        print("Результаты stdio и HTTP совпали", reference)
        if use_sdk:
            os.environ["NO_PROXY"] = "127.0.0.1"
            asyncio.run(sdk(f"http://127.0.0.1:{port}/mcp", reference))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk", action="store_true")
    test(p.parse_args().sdk)

#!/usr/bin/env python3
"""Клиент MCP на стандартной библиотеке: запускает сервер, ведёт обмен по stdio и печатает сообщения.

    python3 mcp_probe.py                          рукопожатие, список инструментов и два вызова
    python3 mcp_probe.py --domain onegin

В блокноте:  c = StdioClient(["python3", "mcp_server.py"]); c.request("tools/list"); c.close()
"""
import argparse
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


class StdioClient:
    """Клиент старой эпохи протокола: initialize, затем запросы. Ответы читаются по строке, по номеру id."""

    def __init__(self, cmd, show=True, version="2025-06-18"):
        self.p = subprocess.Popen(cmd, cwd=str(HERE), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, universal_newlines=True, encoding="utf-8", bufsize=1)
        self.n, self.show = 0, show
        self.request("initialize", {"protocolVersion": version, "capabilities": {},
                                    "clientInfo": {"name": "mcp_probe", "version": "1.0"}})
        self.notify("notifications/initialized")

    def _send(self, msg):
        line = json.dumps(msg, ensure_ascii=False)
        if self.show:
            print("→", line[:300] + ("…" if len(line) > 300 else ""))
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def notify(self, method, params=None):
        self._send({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})})

    def request(self, method, params=None):
        self.n += 1
        self._send({"jsonrpc": "2.0", "id": self.n, "method": method, **({"params": params} if params else {})})
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("сервер закрыл канал")
            reply = json.loads(line)
            if reply.get("id") == self.n:
                if self.show:
                    print("←", line.strip()[:300] + ("…" if len(line) > 300 else ""))
                return reply

    def call(self, name, **arguments):
        """Вызов инструмента. Возвращает разобранный результат: JSON из текстового блока ответа."""
        reply = self.request("tools/call", {"name": name, "arguments": arguments})
        if "error" in reply:
            return reply["error"]
        return json.loads(reply["result"]["content"][0]["text"])

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["editor", "onegin"], default="editor")
    a = ap.parse_args()
    c = StdioClient([sys.executable, str(HERE / "mcp_server.py"), "--domain", a.domain])
    names = [t["name"] for t in c.request("tools/list")["result"]["tools"]]
    print("инструменты:", ", ".join(names))
    if a.domain == "editor":
        c.call("graph_deps", record_id="R65")
        c.call("verify_answer", answer="Требование 6.5 зависит от раздела 6 [S06] и требования 6.1 [R61], срок 21 день [R66].")
    else:
        c.call("graph_search", query="Как Онегин ответил на письмо Татьяны")
        c.call("verify_answer", answer="Онегин ответил в саду [4.XII], позже писал ей сам [8.ПО].")
    c.close()


if __name__ == "__main__":
    main()

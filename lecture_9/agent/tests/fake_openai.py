#!/usr/bin/env python3
"""Поддельный OpenAI-совместимый сервер: проверка пути к модели без ключа. Python 3.8+, стандартная библиотека.

    python3 tests/fake_openai.py --plan plan.json --log requests.jsonl      первая строка вывода: номер порта

План: {"calls": [["graph_deps", {"record_id": "R65"}], ...], "answer": "текст ответа"}.
Номер шага равен числу сообщений role=tool в присланной истории, поэтому сервер не хранит состояния.
Имя инструмента ищется по окончанию: Goose добавляет префикс расширения, kurs__graph_deps.
Запрос без поля tools (Goose так просит заголовок сессии) получает короткий текст.
Каждый запрос пишется в журнал вместе с путём и заголовками Authorization и OpenAI-Project.
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

ARGS = PLAN = None


def find(tools, name):
    for t in tools:
        n = (t.get("function") or {}).get("name", "")
        if n == name or n.endswith("__" + name):
            return n
    return None


def plan_step(req):
    tools, msgs = req.get("tools") or [], req.get("messages") or []
    if not tools:
        return {"role": "assistant", "content": "Сеанс агента"}
    step = sum(1 for m in msgs if m.get("role") == "tool")
    calls = PLAN.get("calls", [])
    if step < len(calls):
        name, args = calls[step]
        full = find(tools, name)
        if full is None:
            return {"role": "assistant", "content": f"инструмента {name} в запросе нет"}
        return {"role": "assistant", "content": "",
                "tool_calls": [{"id": f"call_{step + 1}", "type": "function",
                                "function": {"name": full, "arguments": json.dumps(args, ensure_ascii=False)}}]}
    return {"role": "assistant", "content": PLAN.get("answer", "")}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, json.dumps({"object": "list", "data": [{"id": "fake-model", "object": "model"}]}))

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        if ARGS.log:
            with open(ARGS.log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"path": self.path, "authorization": self.headers.get("Authorization", ""),
                                    "openai_project": self.headers.get("OpenAI-Project", ""), "body": req},
                                   ensure_ascii=False) + "\n")
        msg = plan_step(req)
        p = len(json.dumps(req, ensure_ascii=False)) // 3
        c = max(1, len(json.dumps(msg, ensure_ascii=False)) // 3)
        usage = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}
        base = {"id": "chatcmpl-fake", "created": int(time.time()), "model": req.get("model", "fake")}
        finish = "tool_calls" if msg.get("tool_calls") else "stop"
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            delta = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("tool_calls"):
                delta["tool_calls"] = [dict(tc, index=i) for i, tc in enumerate(msg["tool_calls"])]
            for e in (dict(base, object="chat.completion.chunk", choices=[{"index": 0, "delta": delta, "finish_reason": None}]),
                      dict(base, object="chat.completion.chunk", choices=[{"index": 0, "delta": {}, "finish_reason": finish}]),
                      dict(base, object="chat.completion.chunk", choices=[], usage=usage)):
                self.wfile.write(b"data: " + json.dumps(e, ensure_ascii=False).encode("utf-8") + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            return
        self._send(200, json.dumps(dict(base, object="chat.completion", usage=usage,
                                        choices=[{"index": 0, "message": msg, "finish_reason": finish}]), ensure_ascii=False))


def main():
    global ARGS, PLAN
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--log", default="")
    ap.add_argument("--port", type=int, default=0)
    ARGS = ap.parse_args()
    PLAN = json.load(open(ARGS.plan, encoding="utf-8"))
    srv = HTTPServer(("127.0.0.1", ARGS.port), Handler)
    print(srv.server_address[1], flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

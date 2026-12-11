"""Ядро сервера MCP на чистом Python: каталог инструментов и цикл «строка запроса → строка ответа»."""
import json
import sys

TOOLS = {}          # имя инструмента -> функция и её описание


def tool(description, **args):
    """Записать функцию в каталог. args: имя аргумента = тип в JSON Schema."""
    def add(func):
        spec = {"name": func.__name__, "description": description,
                "inputSchema": {"type": "object",
                                "properties": {a: {"type": t} for a, t in args.items()},
                                "required": list(args)}}
        TOOLS[func.__name__] = (func, spec)
        return func
    return add


def handle(method, params):
    """Ответить на один запрос. Неизвестный метод — исключение KeyError."""
    if method == "server/discover":                      # протокол 2026-07-28: кто ты и что умеешь
        return {"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}},
                "resultType": "complete", "ttlMs": 0, "cacheScope": "private"}
    if method == "initialize":                           # протокол до 2025-11-25: рукопожатие
        return {"protocolVersion": params["protocolVersion"], "capabilities": {"tools": {}},
                "serverInfo": {"name": "mcp_min", "version": "1.0"}}
    if method == "tools/list":                           # каталог
        return {"tools": [spec for _, spec in TOOLS.values()],
                "resultType": "complete", "ttlMs": 0, "cacheScope": "private"}
    if method == "tools/call":                           # вызов
        func, _ = TOOLS[params["name"]]
        try:
            text, failed = str(func(**params.get("arguments", {}))), False
        except Exception as error:                       # ошибка инструмента — тоже ответ
            text, failed = f"ошибка: {error}", True
        return {"content": [{"type": "text", "text": text}], "isError": failed, "resultType": "complete"}
    raise KeyError(method)


def serve():
    """Цикл сервера: одно сообщение — одна строка."""
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        message = json.loads(line)
        if "id" not in message:                          # уведомление: ответа не ждут
            continue
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        try:
            reply["result"] = handle(message["method"], message.get("params", {}))
        except KeyError as error:
            reply["error"] = {"code": -32601, "message": f"нет такого метода или инструмента: {error}"}
        print(json.dumps(reply, ensure_ascii=False), flush=True)

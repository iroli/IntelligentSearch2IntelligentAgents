"""Локальный учебный сервер MCP для одного пользователя. stdio либо --http ПОРТ."""
from argparse import ArgumentParser
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import sys
import secrets

from mcp_graph import Editor, INDEX, TOOLS, SCHEMA, answer_text
from message_json import load_message

MODERN = "2026-07-28"
LEGACY = "2025-11-25"
META = "io.modelcontextprotocol/"
INFO = {"name": "editor-lab", "version": "1.0"}
CAPS = {"tools": {}, "resources": {}, "prompts": {}}
SCHEMA_URI = "kurs://graph/schema"
RECORD = "kurs://record/"
PROMPT = "editor_question"
READ = {"server/discover", "tools/list", "resources/list", "prompts/list",
        "resources/read", "resources/templates/list"}
MAX_BYTES = 65536


def failure(i, code, message, **data):
    error = {"code": code, "message": message}
    if data:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": i, "error": error}


def safe_json(body):
    try:
        value = load_message(body.decode("utf-8"))
        json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8")
        return value
    except (ValueError, RecursionError):
        return None


class Server:
    def __init__(self):
        self.editor = Editor()

    def reply(self, message, session):
        if (not isinstance(message, dict) or message.get("jsonrpc") != "2.0"
                or not isinstance(message.get("method"), str)):
            return failure(None, -32600, "Некорректный запрос")
        method = message["method"]
        i = message.get("id")
        if "id" not in message:
            if method == "notifications/initialized" and session.get("phase") == "sent":
                session["phase"] = "active"
            return None
        if type(i) not in (int, str):
            return failure(None, -32600, "Нужен номер или строка id")
        p = message.get("params", {})
        if not isinstance(p, dict) or not isinstance(p.get("_meta", {}), dict):
            return failure(i, -32602, "Требуются объекты params и _meta")

        meta = p.get("_meta", {})
        modern = META + "protocolVersion" in meta
        if not modern and method == "initialize":
            if (not isinstance(p.get("protocolVersion"), str) or not isinstance(p.get("capabilities"), dict)
                    or not isinstance(p.get("clientInfo"), dict) or session.get("phase")):
                return failure(i, -32602, "Проверьте поля и порядок инициализации")
            session["phase"] = "sent"
            return dict(jsonrpc="2.0", id=i, result=dict(protocolVersion=LEGACY,
                                                         capabilities=CAPS, serverInfo=INFO))
        if modern:
            requested = meta[META + "protocolVersion"]
            if not isinstance(requested, str) or not isinstance(meta.get(META + "clientCapabilities"), dict):
                return failure(i, -32602, "Проверьте тип версии и наличие возможностей клиента")
            if requested != MODERN:
                return failure(i, -32022, "Версия запроса не поддерживается",
                               supported=[MODERN, LEGACY], requested=requested)
        elif session.get("phase") != "active":
            return failure(i, -32602, "Нужны версия и возможности в _meta или завершённая инициализация")
        try:
            result = self.dispatch(method, p, modern)
        except LookupError:
            return failure(i, -32601, "Метод не найден")
        except ValueError as error:
            code = -32002 if method == "resources/read" and not modern and "uri" in p else -32602
            return failure(i, code, str(error))
        if modern:
            result.update(resultType="complete", _meta={META + "serverInfo": INFO})
            if method in READ:
                result.update(ttlMs=0, cacheScope="private")
        return dict(jsonrpc="2.0", id=i, result=result)

    def dispatch(self, method, p, modern):
        if method == "server/discover" and modern:
            return dict(supportedVersions=[MODERN, LEGACY], capabilities=CAPS)
        if method == "ping" and not modern:
            return {}
        if method == "tools/list":
            return {"tools": TOOLS}
        if method == "tools/call":
            name, args = p.get("name"), p.get("arguments", {})
            if not isinstance(name, str) or name not in INDEX:
                raise ValueError("Неизвестный инструмент")
            if not isinstance(args, dict):
                raise ValueError("В поле arguments нужен объект")
            try:
                value = self.editor.call(name, args)
            except ValueError as error:
                return {"content": [{"type": "text", "text": str(error)}], "isError": True}
            return {"content": answer_text(value), "structuredContent": value, "isError": False}
        if method == "resources/list":
            return {"resources": [dict(uri=SCHEMA_URI, name="Схема графа", mimeType="text/plain")]}
        if method == "resources/templates/list":
            record = dict(uriTemplate=RECORD + "{id}", name="Запись положения", mimeType="text/plain")
            return {"resourceTemplates": [record]}
        if method == "resources/read":
            uri = p.get("uri")
            if uri == SCHEMA_URI:
                value = SCHEMA
            elif isinstance(uri, str) and uri.startswith(RECORD) and uri[len(RECORD):] in self.editor.rules:
                rule = self.editor.rules[uri[len(RECORD):]]
                value = rule["название"] + "\n" + rule["формулировка"]
            else:
                raise ValueError("Ресурс не найден")
            return {"contents": [dict(uri=uri, mimeType="text/plain", text=value)]}
        if method == "prompts/list":
            return {"prompts": [dict(name=PROMPT, arguments=[dict(name="question", required=True)])]}
        if method == "prompts/get":
            args = p.get("arguments")
            if (p.get("name") != PROMPT or not isinstance(args, dict) or set(args) != {"question"}
                    or not isinstance(args["question"], str) or not 1 <= len(args["question"].strip()) <= 800):
                raise ValueError("Нужны editor_question и непустой параметр question")
            text = ("Найди пункт положения и прочти его полностью. Ссылайся на полученные записи. "
                    "Если данных недостаточно, сообщи об этом.\nВопрос редактора\n" + args["question"])
            return {"messages": [dict(role="user", content=dict(type="text", text=text))]}
        raise LookupError


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def stdio():
    app, session = Server(), {}
    while raw := sys.stdin.buffer.readline(MAX_BYTES + 1):
        if len(raw) > MAX_BYTES:
            raise SystemExit("Превышен предел сообщения")
        msg = safe_json(raw)
        reply = (failure(None, -32700, "Ошибка JSON") if msg is None and raw.strip() != b"null"
                 else app.reply(msg, session))
        if reply is not None:
            sys.stdout.buffer.write(encode(reply) + b"\n")
            sys.stdout.buffer.flush()
# Небольшой однопользовательский вариант с синхронными вызовами и обычными ответами JSON.
def http_server(port=0):
    app, sessions = Server(), {}

    class HTTP(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(5)
            super().setup()

        def send(self, code, value=None, session=None):
            body = b"" if value is None else encode(value)
            self.send_response(code)
            if value is not None:
                self.send_header("Content-Type", "application/json")
            if session:
                self.send_header("Mcp-Session-Id", session)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.send(405)

        def do_POST(self):
            if self.path != "/mcp":
                return self.send(404)
            # Никаких браузерных источников. Только локальный клиент практикума.
            if ("Origin" in self.headers or self.headers.get_all("Host") != [f"127.0.0.1:{self.server.server_port}"]):
                return self.send(403)
            if self.headers.get_content_type() != "application/json":
                return self.send(415)
            if "Transfer-Encoding" in self.headers or len(self.headers.get_all("Content-Length", [])) != 1:
                return self.send(400)
            try:
                length = int(self.headers["Content-Length"])
            except ValueError:
                return self.send(400)
            if length < 1 or length > MAX_BYTES:
                return self.send(413)
            raw = self.rfile.read(length)
            msg = safe_json(raw)
            if not isinstance(msg, dict):
                invalid = msg is None and raw.strip() != b"null"
                return self.send(400, failure(None, -32700 if invalid else -32600, "Неверное сообщение"))
            p = msg.get("params")
            meta = p.get("_meta") if isinstance(p, dict) else None
            v = meta.get(META + "protocolVersion") if isinstance(meta, dict) else None
            method, i = msg.get("method"), msg.get("id")
            sid = self.headers.get("Mcp-Session-Id")
            header_v = self.headers.get("MCP-Protocol-Version")
            conn = {}
            if v is not None or header_v == MODERN:
                mirror = {"MCP-Protocol-Version": v, "Mcp-Method": method}
                if not v or not isinstance(method, str):
                    return self.send(400, failure(i, -32602, "Не указана версия или метод"))
                if method in ("tools/call", "resources/read", "prompts/get"):
                    mirror["Mcp-Name"] = p.get("uri" if method == "resources/read" else "name")
                if any(not value or self.headers.get_all(k) != [value] for k, value in mirror.items()):
                    return self.send(400, failure(i, -32020, "Сверьте заголовки и тело"))
            elif method != "initialize":
                if sid not in sessions:
                    return self.send(404 if sid else 400)
                if header_v != LEGACY:
                    return self.send(400)
                conn = sessions[sid]
            result = app.reply(msg, conn)
            if result is None:
                return self.send(202)
            if method == "initialize" and "result" in result:
                if len(sessions) >= 32:
                    return self.send(503)
                key = secrets.token_hex(16)
                sessions[key] = conn
                return self.send(200, result, key)
            code = result.get("error", {}).get("code")
            if code == -32601 and v == MODERN:
                status = 404
            elif code in {-32020, -32021, -32022, -32600} or (
                    v and not isinstance(meta.get(META + "clientCapabilities"), dict)):
                status = 400
            else:
                status = 200
            return self.send(status, result)

    return HTTPServer(("127.0.0.1", port), HTTP)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--http", type=int, metavar="ПОРТ")
    parser.add_argument("--clarify", action="store_true",
                        help="В опыте Е2 явным образом назвать задачу составления списка к заседанию")
    opt = parser.parse_args()
    if opt.clarify:
        INDEX["ready_articles"]["description"] = (
            "Какие статьи готовы к заседанию редакции? Сверить журнал и составить список по R61, R62, R65 и R66."
        )
    if opt.http is None:
        stdio()
    else:
        with http_server(opt.http) as net:
            print(f"Сервер редактора готов, http://127.0.0.1:{net.server_port}/mcp", file=sys.stderr)
            net.serve_forever()

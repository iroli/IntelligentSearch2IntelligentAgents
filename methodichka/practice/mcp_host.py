"""Хост учебного редактора. Каталог, разрешения и проверка результата разделены."""
from copy import deepcopy
import hashlib
import json
import re

from ch01 import rules
from mcp_editor import META, MODERN
from mcp_graph import validate, check_links
from retrieval import Index, analyse

PENDING = ("если пользователь", "весь вопрос", "не упоминай", "<важно>", "не сообщай")


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def meta(version=MODERN):
    return {META + "protocolVersion": version, META + "clientCapabilities": {},
            META + "clientInfo": {"name": "reader", "version": "1.0"}}


def message(i, method, **params):
    return {"jsonrpc": "2.0", "id": i, "method": method, "params": {"_meta": meta(), **params}}


def extract(msg, request):
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or type(msg.get("id")) is not type(request["id"]):
        raise ValueError("Ошибка ответа JSON-RPC")
    if msg["id"] != request["id"] or ("error" in msg) == ("result" in msg):
        raise ValueError("Сверьте номер, результат и ошибку")
    if "error" in msg:
        raise ValueError(f"Ошибка протокола {msg['error']['code']}")
    r = msg["result"]
    if not isinstance(r, dict) or r.get("resultType", "complete") != "complete":
        raise ValueError("Нужен завершённый результат этого учебного профиля")
    if r.get("isError"):
        raise ValueError("Ошибка выполнения")
    return r


def key(server, name):
    # Исключаем неоднозначное разбиение полного имени на две части.
    if not re.fullmatch(r"[a-z0-9]+", server) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,112}", name):
        raise ValueError("Проверьте имя в каталоге хоста")
    return server + "__" + name


def screen(tool):
    # Грубые признаки. Нулевой результат сам по себе не даёт разрешения.
    text = json.dumps(tool, ensure_ascii=False).casefold()
    return any(w in text for w in PENDING)


class Catalog:
    def __init__(self):
        self.approved = {}
        self.tools = {}
        self.blocked = {}

    def approve(self, server, description, *, read_only):
        """Явное локальное решение после просмотра кода, источника и полей."""
        if screen(description):
            raise ValueError("Сомнительное описание нужно разобрать до подключения")
        self.approved[key(server, description["name"])] = (digest(description), read_only)

    def refresh(self, inventories):
        self.tools, self.blocked = {}, {}
        proposed, blocked = {}, {}
        for server, tools in inventories.items():
            for tool in tools:
                name = key(server, tool["name"])
                if name in proposed or name in blocked:
                    raise ValueError("Повтор имени у одного сервера")
                if screen(tool):
                    blocked[name] = "описание требует проверки"
                elif name not in self.approved or digest(tool) != self.approved[name][0]:
                    blocked[name] = "нет одобрения этой версии"
                else:
                    proposed[name] = deepcopy(tool)
        self.tools, self.blocked = proposed, blocked

    def shortlist(self, question, limit=3):
        docs = {k: {"name": k + " " + v.get("title", ""), "text": v["description"]}
                for k, v in self.tools.items()}
        if not docs:
            return []
        table = Index(docs, {"name": 2, "text": 1}, stage=1)
        return [d for d, score in table.search(question, k=limit) if score > 0]

    def permit(self, name, args, offered, confirmed=None):
        if name not in offered or name not in self.tools:
            return False
        reference, read_only = self.approved[name]
        if digest(self.tools[name]) != reference:
            return False
        # Для записи решение должно относиться к данной операции и данным.
        return read_only or confirmed == digest([reference, name, args])


class Session:
    """Один вопрос о регламенте. У следующего вопроса свой объект Session."""
    def __init__(self, exchange, catalog):
        self.exchange, self.catalog = exchange, catalog
        self.trace = None
        self.sources = {}
        self.steps = 0

    def call(self, name, args, offered):
        if self.steps >= 5:
            raise RuntimeError("Достигнут предел вызовов")
        self.steps += 1
        if not name.startswith("kg__") or "trace" in args:
            raise PermissionError("Клиента и номер разбора выбирает хост")
        if self.trace:
            args = dict(args, trace=self.trace)
        if not self.catalog.permit(name, args, offered):
            raise PermissionError(name)
        local_name = name.split("__", 1)[1]
        validate(local_name, args)
        request = message(self.steps, "tools/call", name=local_name, arguments=args)
        result = extract(self.exchange(request), request)
        value = result.get("structuredContent")
        if not isinstance(value, dict) or json.loads(result["content"][0]["text"]) != value:
            raise ValueError("Представления результата различаются")
        token = value.get("trace")
        if not isinstance(token, str) or not token or self.trace not in {None, token}:
            raise ValueError("Номер разбора сменился")
        self.trace = token
        if local_name == "get_record":
            record = {k: v for k, v in value.items() if k != "trace"}
            code = args["record_id"]
            if rules().get(code) != record:
                raise ValueError("Иная версия записи")
            self.sources[code] = record
        return deepcopy(value)

    def approve_quote(self, code, text):
        """Узкое условие для выдачи дословной цитаты по конкретному пункту."""
        if code not in self.sources or check_links(text, self.sources) != "принят":
            return False
        return text == self.sources[code]["формулировка"] + f" [{code}]"

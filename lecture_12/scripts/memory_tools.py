#!/usr/bin/env python3
"""Сервер памяти MCP практикума 3: долговременная память агента как отдельный сервер (лекции 10 и 11).

    python3 scripts/kg_server.py --module memory_tools

Память общая для всех хостов пользователя, поэтому политика записи живёт на сервере, а не в каждом хосте:
предпочтения — только со слов пользователя, навыки — только после проверенного ответа, текст с признаками внедрённой
инструкции не записывается. Запись идемпотентна по ключу. Удаление записи помечено destructiveHint: хост спрашивает
подтверждение человека. Записи хранятся в runs/memory.jsonl.
"""
import contextlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
with contextlib.redirect_stdout(sys.stderr):
    import hp_memory as M                       # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
import os
STORE = pathlib.Path(os.environ.get("HP_MEMORY_STORE", ROOT / "runs" / "memory.jsonl"))   # блокнот задаёт свой файл
STORE.parent.mkdir(exist_ok=True)
MEM = M.LongTermMemory(STORE)

SERVER_NAME = "hp-memory"
SERVER_VERSION = "1.0"
INSTRUCTIONS = ("Долговременная память агента о мире книг о Гарри Поттере: предпочтения пользователя, эпизоды прошлых "
                "сессий, навыки. Перед ответом вызывай recall; предпочтение пользователя записывай через remember с "
                "source=пользователь только тогда, когда пользователь сказал его сам.")
READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}

TOOLS = [
    {"name": "remember", "title": "Записать в память",
     "description": ("Записать в долговременную память. kind: эпизод, предпочтение, факт, навык. source: пользователь, "
                     "проверенный ответ, инструмент. Предпочтения — только со слов пользователя. key — ключ записи: "
                     "повтор с тем же ключом и текстом не создаёт дубля, новый текст по ключу заменяет старый."),
     "inputSchema": {"type": "object", "properties": {
         "text": {"type": "string"}, "kind": {"type": "string", "enum": ["эпизод", "предпочтение", "факт", "навык"]},
         "source": {"type": "string", "enum": ["пользователь", "проверенный ответ", "инструмент"]},
         "importance": {"type": "number", "minimum": 0, "maximum": 1}, "key": {"type": "string"}},
         "required": ["text", "kind", "source"], "additionalProperties": False},
     "outputSchema": {"type": "object"},
     "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}},
    {"name": "recall", "title": "Вспомнить",
     "description": "Записи памяти, ближайшие к запросу: оценка = давность + важность + близость.",
     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer", "minimum": 1, "maximum": 10}},
                     "required": ["query"], "additionalProperties": False},
     "outputSchema": {"type": "object"}, "annotations": READ_ONLY},
    {"name": "forget", "title": "Удалить запись",
     "description": "Пометить запись памяти недействующей по её номеру. Необратимо для текущей сессии: нужен согласие пользователя.",
     "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"], "additionalProperties": False},
     "outputSchema": {"type": "object"},
     "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": False}},
]
TOOL_BY_NAME = {t["name"]: t for t in TOOLS}


def call_tool(name, args):
    if name not in TOOL_BY_NAME:
        raise KeyError(name)
    args = dict(args or {})
    props = TOOL_BY_NAME[name]["inputSchema"]["properties"]
    extra = [k for k in args if k not in props]
    missing = [k for k in TOOL_BY_NAME[name]["inputSchema"]["required"] if not args.get(k)]
    if extra or missing:
        return {"ошибка": f"лишние аргументы {extra}, не хватает {missing}"}, True
    for k, p in props.items():
        if "enum" in p and k in args and args[k] not in p["enum"]:
            return {"ошибка": f"{k} принимает значения: {', '.join(p['enum'])}"}, True
    if name == "remember":
        r = MEM.write(args["text"], kind=args["kind"], source=args["source"], importance=float(args.get("importance", 0.5)),
                      key=args.get("key"))
        return r, not r["записано"] and "повтор" not in r.get("причина", "")
    if name == "recall":
        return {"записи": MEM.recall(args["query"], k=int(args.get("k", 3)))}, False
    if name == "forget":
        found = [r for r in MEM.records if r["id"] == args["id"]]
        if not found:
            return {"ошибка": f"нет записи {args['id']}"}, True
        MEM.rollback([args["id"]])
        return {"удалено": args["id"]}, False


def tool_result(structured, is_error):
    res = {"content": [{"type": "text", "text": json.dumps(structured, ensure_ascii=False)}], "isError": is_error}
    if not is_error:
        res["structuredContent"] = structured
    return res


RESOURCES, RESOURCE_TEMPLATES, PROMPTS = [], [], []


def read_resource(uri):
    raise KeyError(uri)


def get_prompt(name, arguments):
    raise KeyError(name)

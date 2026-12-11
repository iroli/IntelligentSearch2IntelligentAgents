#!/usr/bin/env python3
"""Тот же сервер MCP лекции 11 на официальном SDK: пакет mcp 2.x, класс MCPServer, Python 3.10+.

    python3.12 kg_server_sdk.py                         транспорт stdio
    python3.12 kg_server_sdk.py --http 8766             потоковый HTTP на 127.0.0.1:8766, конечная точка /mcp

В mcp 2.x класс FastMCP переименован в MCPServer; импорт mcp.server.fastmcp падает с подсказкой.
SDK сам ведёт оба поколения протокола (2025-11-25 с initialize и 2026-07-28 без рукопожатия), строит inputSchema
по сигнатуре функции, outputSchema по аннотации результата и превращает ToolError в результат с isError=true.
Логика инструментов общая с kg_server.py: модуль kg_tools.py.
"""
import argparse
import contextlib
import json
import os
import sys
from typing import Annotated, Any, Optional

from pydantic import Field

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
with contextlib.redirect_stdout(sys.stderr):
    import kg_tools as k                                  # noqa: E402

from mcp.server.mcpserver import MCPServer               # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError    # noqa: E402
from mcp_types import ToolAnnotations                    # noqa: E402

mcp = MCPServer(k.SERVER_NAME, version=k.SERVER_VERSION, instructions=k.INSTRUCTIONS)
RO = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
Trace = Annotated[Optional[str], Field(description="идентификатор протокола вызовов из прошлого результата")]


def run(name, **args):
    """Вызов общей реализации: ошибка выполнения превращается в ToolError, SDK вернёт её с isError=true."""
    args = {a: v for a, v in args.items() if v is not None}
    structured, is_error = k.call_tool(name, args)
    if is_error:
        raise ToolError(structured["ошибка"])
    return structured


def desc(name):
    return k.TOOL_BY_NAME[name]["description"]


@mcp.tool(title="Поиск по положению", description=desc("search"), annotations=RO)
def search(query: Annotated[str, Field(description="вопрос или ключевые слова")],
           k: Annotated[int, Field(ge=1, le=10, description="сколько записей вернуть")] = 5,
           trace: Trace = None) -> dict[str, Any]:
    return run("search", query=query, k=k, trace=trace)


@mcp.tool(title="Запись положения", description=desc("get_record"), annotations=RO)
def get_record(record_id: Annotated[str, Field(pattern=r"^[RSTrst]\d{2}$", description="номер записи, например R65")],
               trace: Trace = None) -> dict[str, Any]:
    return run("get_record", record_id=record_id, trace=trace)


@mcp.tool(title="Запрос SPARQL к графу", description=desc("sparql_query"), annotations=RO)
def sparql_query(query: Annotated[str, Field(description="текст запроса SELECT или ASK")],
                 limit: Annotated[int, Field(ge=1, le=100)] = 20,
                 trace: Trace = None) -> dict[str, Any]:
    return run("sparql_query", query=query, limit=limit, trace=trace)


@mcp.tool(title="Статьи, готовые к решению", description=desc("ready_articles"), annotations=RO)
def ready_articles(trace: Trace = None) -> dict[str, Any]:
    return run("ready_articles", trace=trace)


@mcp.tool(title="Проверка ответа", description=desc("verify_answer"), annotations=RO)
def verify_answer(answer: Annotated[str, Field(description="полный текст ответа")],
                  trace: Annotated[str, Field(description="идентификатор протокола вызовов")]) -> dict[str, Any]:
    return run("verify_answer", answer=answer, trace=trace)


@mcp.resource("kurs://graph/schema", name="graph-schema", title="Схема графа знаний", mime_type="text/markdown")
def graph_schema() -> str:
    return k.read_resource("kurs://graph/schema")["text"]


@mcp.resource("kurs://regulation/index", name="regulation-index", title="Оглавление положения",
              mime_type="text/markdown")
def regulation_index() -> str:
    return k.read_resource("kurs://regulation/index")["text"]


@mcp.resource("kurs://record/{id}", name="record", title="Запись положения", mime_type="application/json")
def record(id: str) -> str:
    return k.read_resource(f"kurs://record/{id}")["text"]


@mcp.prompt(title="Вопрос редактора с проверкой")
def editor_question(question: str) -> str:
    return k.get_prompt("editor_question", {"question": question})["messages"][0]["content"]["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", type=int, metavar="PORT")
    a = ap.parse_args()
    if a.http:
        mcp.run("streamable-http", host="127.0.0.1", port=a.http)
    else:
        mcp.run("stdio")


if __name__ == "__main__":
    main()

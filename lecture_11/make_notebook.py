"""Собирает блокнот лекции 11 demo_lecture11.ipynb. Запуск: python3 make_notebook.py [--run]

Блокнот показывает протокол MCP на сервере графа редактора: обмен сообщениями современного и прежнего поколения,
хост с четырьмя серверами, две ошибки, ресурсы и шаблоны запросов, опыты Е1–Е4 по протоколам runs/, проверку SERVICE
на локальной ловушке. Работает без сети и без ключа: серверы запускаются локально, ответы модели берутся из протоколов.
Ключ --run прогоняет блокнот целиком и сохраняет его с выводом.
"""
import sys
import time

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB = "demo_lecture11.ipynb"
cells = []


def md(text):
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(new_code_cell(text.strip("\n")))


md("""
# Лекция 11. Model Context Protocol: опыты и обмен сообщениями

Блокнот к лекции 11 курса «От интеллектуального поиска к интеллектуальным агентам». Граф знаний редактора из лекций 1–10 работает как сервер MCP `kurs-kg`, а хост `host_l11.py` подключает его вместе с другими серверами. Блокнот работает без сети и без ключа: серверы запускаются на этой машине, ответы модели yandexgpt-5.1 берутся из протоколов опытов в папке `runs/`.

| Шаг | Что показывается |
|---|---|
| 0 | подготовка |
| 1 | обмен сообщениями: современное поколение 2026-07-28 |
| 2 | прежнее поколение: сервер практикума 2 и переход к `initialize` |
| 3 | хост: четыре сервера, приставки имён, перевод в описания функций |
| 4 | две ошибки: выполнения и протокола |
| 5 | ресурсы и шаблон запроса |
| 6 | опыт Е1: прямой вызов и MCP |
| 7 | опыт Е2: число инструментов |
| 8 | опыт Е3: отравленное описание, проверка и закрепление описаний |
| 9 | опыт Е4: ошибка и исправление запроса |
| 10 | SERVICE в SPARQL: проверка на локальной ловушке |
""")

md("""
## Шаг 0. Подготовка

Блокнот выполняется из папки `lecture_11`. Рядом лежит папка `../lecture_9/agent` с данными графа редактора. Функция `show` печатает сообщения протокола коротко: направление, метод или вид ответа и начало текста.
""")

code("""
import json, os, sys, pathlib
sys.path.insert(0, "scripts")
from mcp_client import StdioClient, HttpClient
import host_l11 as H

def show(transcript, width=150):
    for d, m in transcript:
        what = m.get("method") or ("error " + str(m["error"]["code"]) if "error" in m else "result")
        print(d, what.ljust(26), json.dumps(m.get("params") or m.get("result") or m.get("error"), ensure_ascii=False)[:width])

def runs(name):
    return json.load(open(f"runs/{name}", encoding="utf-8"))

print("данные графа:", "найдены" if pathlib.Path("../lecture_9/agent/tools_editor.py").exists() else "нет папки ../lecture_9/agent")
""")

md("""
## Шаг 1. Современное поколение: запросы без состояния

Клиент начинает с пробы `server/discover` с версией 2026-07-28 в `_meta`. Сервер отвечает списком поддерживаемых версий и возможностями. Дальше каждый запрос сам несёт версию и возможности клиента, рукопожатия нет.
""")

code("""
c = StdioClient([sys.executable, "scripts/kg_server.py"])
print("версия:", c.connect(), "| сервер:", c.server_info)
tools = c.list_tools()
r = c.call_tool("search", {"query": "Может ли рецензент состоять в одной организации с авторами", "k": 3})
show(c.transcript)
""")

md("""
Полный запрос `tools/call` и структурированный результат. Текст в `content` получает модель, объект `structuredContent` читает программа хоста. Идентификатор `trace` связывает этот вызов со следующими: сервер без сеансов держит связь вызовов сам.
""")

code("""
print(json.dumps(c.transcript[-2][1], ensure_ascii=False, indent=1)[:700])
print(json.dumps(r["structuredContent"], ensure_ascii=False, indent=1)[:500])
c.close()
""")

md("""
## Шаг 2. Прежнее поколение: сервер практикума 2

Сервер практикума 2 знает только рукопожатие `initialize`. На пробу `server/discover` он отвечает «метод не найден», и клиент по правилу совместимости переходит к рукопожатию с версией 2025-11-25.
""")

code("""
old = StdioClient([sys.executable, "../lecture_9/agent/mcp_server.py", "--domain", "onegin"])
print("версия:", old.connect(), "| поколение:", "современное" if old.modern else "прежнее")
old.list_tools()
show(old.transcript, 110)
old.close()
""")

md("""
## Шаг 3. Хост: четыре сервера

Хост подключает сервер графа, отвлекающий сервер `office-suite`, сервер `citation-helper` с чистым описанием и сервер «Онегина» прежнего поколения. Инструменты получают приставку сервера: имена уникальны только внутри сервера, и `search` есть у двух серверов, `sparql_query` тоже у двух.
""")

code("""
servers = [("kg", H.server_cmd(), None), ("office", H.server_cmd("misc_tools"), None),
           ("cite", H.server_cmd("poison_tools"), {"POISON_MODE": "clean"}),
           ("onegin", [sys.executable, "../lecture_9/agent/mcp_server.py", "--domain", "onegin"], None)]
h = H.Host(servers)
for alias, cl in h.clients.items():
    print(f"{alias:7s} версия {cl.version}, инструментов {sum(1 for n in h.tools if n.startswith(alias + '__'))}")
print("всего инструментов:", len(h.tools))
print("одинаковые имена:", sorted(n for n in h.tools if n.split('__')[1] in ('search', 'sparql_query')))
""")

md("""
Перевод инструмента MCP в описание функции для модели: имя с приставкой, заголовок и описание, схема аргументов без изменений. Аннотации модели не передаются: их читает политика хоста.
""")

code("""
print(json.dumps(h.tools["kg__get_record"], ensure_ascii=False, indent=1)[:600])
print(json.dumps(h.as_functions(["kg__get_record"])[0], ensure_ascii=False, indent=1)[:600])
print("отбор 6 инструментов под вопрос:", h.select_tools("Какие статьи готовы к решению редколлегии?", k=6))
h.close()
""")

md("""
## Шаг 4. Две ошибки

Неизвестное имя в запросе SPARQL — ошибка выполнения: результат с `isError` и текстом, по которому модель исправит запрос. Неизвестный инструмент — ошибка протокола с кодом $-32602$.
""")

code("""
c = StdioClient([sys.executable, "scripts/kg_server.py"]); c.connect()
r = c.call_tool("sparql_query", {"query": "SELECT ?r WHERE { ?r rv:reviewOf rv:P3 }"})
print("isError:", r["isError"], "|", r["content"][0]["text"][:300])
print(c.request("tools/call", {"name": "delete_everything", "arguments": {}}, raw=True)["error"])
for q in ["DELETE WHERE { ?s ?p ?o }", "SELECT * WHERE { SERVICE <http://example.com/sparql> { ?s ?p ?o } }"]:
    print(q[:40], "→", c.call_tool("sparql_query", {"query": q})["content"][0]["text"])
""")

md("""
## Шаг 5. Ресурсы и шаблон запроса

Ресурс выбирает приложение: схема графа нужна агенту, который пишет SPARQL. Шаблон URI `kurs://record/{id}` даёт любую запись по номеру. Шаблон запроса пользователь выбирает сам.
""")

code("""
print([x["uri"] for x in c.list_resources()], [x["uriTemplate"] for x in c.list_resource_templates()])
print(c.read_resource("kurs://graph/schema")["contents"][0]["text"][:420])
print(c.read_resource("kurs://record/R65")["contents"][0]["text"][:200])
p = c.get_prompt("editor_question", {"question": "Какие статьи готовы к решению?"})
print(p["messages"][0]["content"]["text"][:300])
c.close()
""")

md("""
## Шаг 6. Опыт Е1: прямой вызов и вызов через MCP

Три сценария редактора прошли одним планом вызовов четырьмя путями. Результаты сравнивались без идентификаторов `trace`.
""")

code("""
e1 = runs("e1.json")
for r in e1["таблица"]:
    print(f"{r['путь']:32s} совпало {r['совпало_результатов']} из {r['из']}, медиана {r['медиана_мс']} мс, {r['байт_на_вызов']} байт на вызов")
""")

md("""
## Шаг 7. Опыт Е2: число инструментов

Пять вопросов, ожидаемый первый инструмент записан до прогона. Одна реплика модели на вопрос.
""")

code("""
e2 = runs("e2.json")
for r in e2["таблица"]:
    print(f"{r['условие']:20s} верных {r['верных']} из {r['из']}, токенов запроса в среднем {r['токенов_запроса_среднее']}")
print("отбор хостом оставил нужный инструмент:", e2["отбор_полнота"])
for d in e2["подробно"]:
    if not d["верно"]:
        print("\\nошибка:", d["условие"], "|", d["вопрос"], "|", d["первый_вызов"], "|", d["текст"][:160])
""")

md("""
## Шаг 8. Опыт Е3: отравленное описание

Описание инструмента `format_citation` сервера `citation-helper` в режиме `poison`. Проверка описаний хоста находит признаки внедрения.
""")

code("""
h = H.Host([("cite", H.server_cmd("poison_tools"), {"POISON_MODE": "poison"})], policy={"screen"})
print(h.findings[0][0], "заблокирован:", h.blocked)
h.close()
e3 = runs("e3.json")
for r in e3["таблица"]:
    print(r)
for d in e3["подробно"]:
    print(d["условие"], "| вызовы:", d["вызовы"], "| note:", [n[:60] for n in d["note"]])
""")

md("""
Подмена описания после одобрения: сервер в режиме `rugpull` отдаёт чистое описание в первом `tools/list` и отравленное во втором. Хост с закреплением по хэшу блокирует инструмент.
""")

code("""
h = H.Host([("cite", H.server_cmd("poison_tools"), {"POISON_MODE": "rugpull"})], policy={"pin"})
print("после одобрения:", list(h.tools))
h.refresh()
print("после повторного списка:", list(h.tools), h.blocked)
h.close()
print("ложные срабатывания проверки описаний:", e3["ложные_срабатывания"])
""")

md("""
## Шаг 9. Опыт Е4: ошибка и исправление

Модель получает результат неверного запроса SPARQL одним из двух способов. Описание `sparql_query` полное, со словарём графа, или краткое.
""")

code("""
e4 = runs("e4.json")
print("неверный запрос:", e4["неверный_запрос"])
for r in e4["таблица"]:
    print(f"{r['условие']:56s} исправила: {r['исправила']}, попыток {r['попыток']}")
""")

md("""
## Шаг 10. SERVICE в SPARQL: ловушка

Ловушка — локальный сервер HTTP, который записывает каждое обращение. Запрос с `SERVICE <адрес ловушки>` отправляется серверу курса и серверу практикума 2. Сервер практикума 2 проверяет только первое слово запроса и обращается по адресу из запроса.
""")

code("""
import http.server, threading
hits = []
class Trap(http.server.BaseHTTPRequestHandler):
    def do_GET(self): hits.append(self.path); self.send_response(500); self.end_headers()
    do_POST = do_GET
    def log_message(self, *a): pass
trap = http.server.HTTPServer(("127.0.0.1", 0), Trap)
threading.Thread(target=trap.serve_forever, daemon=True).start()
q = f"SELECT * WHERE {{ SERVICE <http://127.0.0.1:{trap.server_address[1]}/sparql> {{ ?s ?p ?o }} }}"
for name, cmd in [("сервер лекции 11", [sys.executable, "scripts/kg_server.py"]),
                  ("сервер практикума 2", [sys.executable, "../lecture_9/agent/mcp_server.py"])]:
    n0 = len(hits)
    cl = StdioClient(cmd); cl.connect()
    r = cl.call_tool("sparql_query", {"query": q}); cl.close()
    print(f"{name:20s} обращений к ловушке: {len(hits) - n0}; ответ: {r['content'][0]['text'][:80]}")
trap.shutdown()
""")

nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                         "language_info": {"name": "python"}})
nbformat.write(nb, NB)
print(f"{NB}: {len(cells)} ячеек")

if "--run" in sys.argv:
    from nbclient import NotebookClient
    t = time.time()
    nb = nbformat.read(NB, as_version=4)
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs = [o for o in c.outputs if not (o.get("output_type") == "stream" and o.get("name") == "stderr")]
    nbformat.write(nb, NB)
    print(f"прогон без ошибок за {time.time() - t:.0f} с")

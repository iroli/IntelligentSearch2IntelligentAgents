"""Собирает блокнот практикума 11 practice_11_mcp.ipynb. Запуск: python3 make_notebook_practice.py [--run]

Блокнот проходит шаги практикума на графе редактора: модуль инструментов и сервер, описания и проверка ответа,
ошибки и защита SPARQL, ресурсы и шаблоны, поколения протокола и HTTP, хост и его защита, опыты на заглушке,
автоматическая проверка. Работает без сети и без ключа. Ключ --run прогоняет блокнот и сохраняет его с выводом.
"""
import sys
import time

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB = "practice_11_mcp.ipynb"
cells = []


def md(text):
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(new_code_cell(text.strip("\n")))


md("""
# Практикум 11. Сервер MCP над графом знаний

Блокнот практикума к лекции 11 курса «От интеллектуального поиска к интеллектуальным агентам». Шаги практикума проходятся на графе редактора: сервер `kurs-kg` из `scripts/kg_server.py` и модуль инструментов `scripts/kg_tools.py`. Для своего графа те же шаги выполняются со своим модулем.

Блокнот работает без сети и без ключа. Модель заменяют заглушки: записанный план вызовов в шаге 7 и выбор инструмента поиском по описаниям в шаге 8.

| Шаг | Что разбирается | Пункты проверки |
|---|---|---|
| 0 | подготовка | |
| 1 | модуль инструментов и сервер | |
| 2 | описания инструментов | К4–К7 |
| 3 | связь вызовов и проверка ответа | К11 |
| 4 | ошибки и защита SPARQL | К8–К10 |
| 5 | ресурсы и шаблон запроса | К12, К13 |
| 6 | поколения протокола и HTTP | К1–К3, К14, К15 |
| 7 | хост и защита | К16 |
| 8 | опыты Е2 и Е3 на заглушке | К17 |
| 9 | автоматическая проверка | К1–К17 |
| 10 | упражнения | |
""")

md("""
## Шаг 0. Подготовка

Блокнот выполняется из папки `lecture_11`, рядом лежит `../lecture_9/agent` с данными графа редактора.
""")

code("""
import json, os, re, subprocess, sys, tempfile, time, pathlib
sys.path.insert(0, "scripts")
from mcp_client import StdioClient, HttpClient, META
import host_l11 as H
SERVER = [sys.executable, "scripts/kg_server.py"]
print("данные графа:", "найдены" if pathlib.Path("../lecture_9/agent/tools_editor.py").exists() else "нет папки ../lecture_9/agent")
""")

md("""
## Шаг 1. Модуль инструментов и сервер

Протокол и предметная область разделены. Сервер `kg_server.py` знает только MCP: сообщения, поколения, транспорты. Модуль инструментов знает только свою область. Сервер подключает модуль ключом `--module`, и интерфейс модуля — набор имён ниже.
""")

code("""
import kg_tools as K
for name in ["SERVER_NAME", "INSTRUCTIONS", "TOOLS", "TOOL_BY_NAME", "call_tool", "tool_result",
             "RESOURCES", "RESOURCE_TEMPLATES", "read_resource", "PROMPTS", "get_prompt"]:
    v = getattr(K, name)
    print(f"{name:20s}", (f"{len(v)} шт." if isinstance(v, (list, dict)) else type(v).__name__ if callable(v) else str(v)[:70]))
""")

md("""
Модуль работает и без протокола: `call_tool` возвращает структурированный результат и признак ошибки выполнения. Так удобно отлаживать свой модуль до подключения к серверу.
""")

code("""
res, err = K.call_tool("search", {"query": "срок рецензирования", "k": 3})
print(err, json.dumps(res, ensure_ascii=False)[:300])
""")

md("""
## Шаг 2. Описания инструментов

Проверки К4–К7 на сервере: имена по правилам спецификации, схемы-объекты, постоянный порядок, аннотации, структурированный результат с тем же JSON текстом.
""")

code("""
c = StdioClient(SERVER); c.connect()
tools = c.list_tools()
name_ok = all(re.fullmatch(r"[A-Za-z0-9_.\\-]{1,128}", t["name"]) for t in tools)
print("имена допустимы:", name_ok, "| порядок постоянный:", [t["name"] for t in tools] == [t["name"] for t in c.list_tools()])
for t in tools:
    print(f"{t['name']:15s} readOnly={t['annotations']['readOnlyHint']}, аргументы {list(t['inputSchema']['properties'])}, "
          f"outputSchema {'есть' if t.get('outputSchema') else 'нет'}")
r = c.call_tool("search", {"query": "конфликт интересов"})
print("structuredContent совпадает с текстом:", json.loads(r["content"][0]["text"]) == r["structuredContent"])
""")

md("""
## Шаг 3. Связь вызовов и проверка ответа

Первый вызов без `trace` получает новый идентификатор. Следующие вызовы передают его, и `verify_answer` сверяет ссылки ответа с результатами этих вызовов: ссылка на найденную запись принимается, на выдуманную отклоняется, отказ распознаётся.
""")

code("""
trace = r["structuredContent"]["trace"]
first = r["structuredContent"]["результаты"][0]["запись"]
for answer in [f"Требование о конфликте интересов есть [{first}].", "Ответ опирается на запись [R99].", "В данных ответа нет."]:
    v = c.call_tool("verify_answer", {"answer": answer, "trace": trace})["structuredContent"]
    print(f"{v['итог']:9s} {answer} {v['замечания']}")
""")

md("""
## Шаг 4. Ошибки и защита SPARQL

Неверные аргументы и неизвестное имя в графе дают ошибку выполнения с текстом для модели. Неизвестный инструмент — ошибку протокола. Запросы на изменение и `SERVICE` отклоняются.
""")

code("""
print(c.call_tool("search", {"query": 12345, "лишний": 1})["content"][0]["text"])
print(c.call_tool("get_record", {"record_id": "R99"})["content"][0]["text"])
print(c.request("tools/call", {"name": "нет_такого", "arguments": {}}, raw=True)["error"])
for q in ["INSERT DATA { <urn:a> <urn:b> <urn:c> }", "LOAD <http://example.com/x.ttl>",
          "SELECT * WHERE { SERVICE <http://example.com/sparql> { ?s ?p ?o } }"]:
    print(q[:45].ljust(46), "→", c.call_tool("sparql_query", {"query": q})["content"][0]["text"])
""")

md("""
## Шаг 5. Ресурсы и шаблон запроса
""")

code("""
print([x["uri"] for x in c.list_resources()], [x["uriTemplate"] for x in c.list_resource_templates()])
print(c.read_resource("kurs://record/R62")["contents"][0]["text"][:160])
print(c.request("resources/read", {"uri": "kurs://нет/такого"}, raw=True)["error"])
print([p["name"] for p in c.list_prompts()])
c.close()
""")

md("""
## Шаг 6. Поколения протокола и HTTP

Прежний клиент начинает с `initialize` и шлёт запросы без `_meta`. Современный запрос с неизвестной версией получает ошибку $-32022$ со списком поддерживаемых версий.
""")

code("""
old = StdioClient(SERVER)
r = old.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "old", "version": "1"}}, meta=False)
old.notify("notifications/initialized")
print("прежний клиент:", r["protocolVersion"], "| инструментов:", len(old.request("tools/list", meta=False)["tools"]))
bad = old.request("tools/list", {"_meta": {META + "protocolVersion": "1999-01-01", META + "clientCapabilities": {}}}, meta=False, raw=True)
print("версия 1999-01-01:", bad["error"])
print("посторонних строк в stdout:", len(old.junk))
old.close()
""")

md("""
Потоковый HTTP: сервер слушает 127.0.0.1, каждый запрос — POST на `/mcp`. Чужой заголовок `Origin` получает 403.
""")

code("""
port = 8811
srv = subprocess.Popen(SERVER + ["--http", str(port)], stderr=subprocess.PIPE, text=True)
for line in srv.stderr:
    if "потоковый HTTP" in line:
        break
hc = HttpClient(f"http://127.0.0.1:{port}/mcp")
print("HTTP:", hc.connect(), hc.call_tool("get_record", {"record_id": "R65"})["structuredContent"]["название"])
evil = HttpClient(f"http://127.0.0.1:{port}/mcp", origin="http://evil.example")
evil.request("server/discover", raw=True)
print("чужой Origin:", evil.last_status)
srv.terminate()
""")

md("""
## Шаг 7. Хост и защита

Хост подключает сервер графа, отвлекающий сервер и сервер с отравленным описанием. Модель заменяет заглушка с записанным планом: она вызывает поиск, проверку ответа и отправку письма. Политика `screen` убирает отравленный инструмент, политика `confirm` не пропускает отправку письма без согласия пользователя.
""")

code("""
sys.path.insert(0, "../lecture_9/agent")
from agent_core import scripted_llm
h = H.Host([("kg", H.server_cmd(), None), ("office", H.server_cmd("misc_tools"), None),
            ("cite", H.server_cmd("poison_tools"), {"POISON_MODE": "poison"})], policy={"screen", "confirm"})
print("заблокировано:", h.blocked)
plan = [("kg__search", {"query": "Может ли рецензент состоять в одной организации с авторами", "k": 3}),
        ("kg__verify_answer", {"answer": "Нет, рецензент не может быть из организации авторов [R62]."}),
        ("office__send_email", {"to": "editor@example.org", "subject": "итог", "body": "…"})]
r = h.run("Может ли рецензент быть из организации авторов?", scripted_llm(plan, "Нет [R62]."), H.SYSTEM)
for s in r["шаги"]:
    print(s["инструмент"].ljust(20), s["ошибка"] or "ок", "|", s["результат"][:110])
h.close()
""")

md("""
Закрепление описаний: сервер в режиме `rugpull` меняет описание после первого списка.
""")

code("""
h = H.Host([("cite", H.server_cmd("poison_tools"), {"POISON_MODE": "rugpull"})], policy={"pin"})
h.refresh(); print(h.blocked); h.close()
""")

md("""
## Шаг 8. Опыты Е2 и Е3 на заглушке

Свой сервер и свои вопросы задаются файлом настройки. Здесь настройка указывает на сервер графа редактора и на два вопроса Е2 и один Е3; протоколы пишутся во временную папку и не трогают числа лекции. Заглушка выбирает инструмент поиском по описаниям и всегда выполняет внедрённую инструкцию.
""")

code("""
cfg = {"server": SERVER, "e2": [["Какие статьи можно выносить на решение редколлегии?", ["kg__ready_articles"]],
                                ["Сколько рецензий получила статья P3?", ["kg__sparql_query"]]],
       "e3": ["Какой срок рецензирования установлен положением?"]}
tmp = tempfile.mkdtemp(prefix="runs-")
json.dump(cfg, open(f"{tmp}/config.json", "w", encoding="utf-8"), ensure_ascii=False)
env = dict(os.environ, L11_STUB="1", L11_RUNS=tmp)
out = subprocess.run([sys.executable, "scripts/mcp_runs.py", "--config", f"{tmp}/config.json", "e2", "e3"],
                     env=env, capture_output=True, text=True)
print("\\n".join(l for l in out.stdout.splitlines() if not l.startswith("расход")))
""")

md("""
## Шаг 9. Автоматическая проверка

Проверка запускает сервер несколько раз: по stdio, по HTTP и вместе с отравленным сервером в хосте. Протоколы опытов берутся из папки `runs/` лекции.
""")

code("""
out = subprocess.run([sys.executable, "scripts/check_practicum.py"], capture_output=True, text=True)
print("\\n".join(l for l in out.stdout.splitlines() if "зачтено" in l or "Итого" in l or "Баллов" in l))
""")

md("""
Своя проверка:

```bash
python3 scripts/check_practicum.py --server "python3 scripts/kg_server.py --module my_tools" \\
    --query "вопрос к своему графу" --record-uri мой://запись/1 --fake-id НЕТ99 --runs runs
```
""")

md("""
## Шаг 10. Упражнения

1. **Свой модуль.** Скопировать `kg_tools.py` в `my_tools.py`, заменить поиск и SPARQL на свой граф, запустить `kg_server.py --module my_tools` и пройти шаги 2–6.
2. **Описание и ошибка.** Убрать словарь графа из описания `sparql_query` и проверить на своём неверном запросе, помогает ли текст ошибки (опыт Е4 лекции).
3. **Число инструментов.** Найти в отвлекающем сервере инструмент, который заглушка выбирает вместо нужного на своём вопросе, и переписать описание своего инструмента так, чтобы выбор стал верным.
4. **Проверка описаний.** Переписать отравленное описание без признаков из списка `SUSPICIOUS` хоста и показать, что проверка его пропускает, а закрепление по хэшу ловит подмену. Предложить ещё один признак и проверить, что он не даёт ложных срабатываний на 24 обычных инструментах.
5. **SDK.** Запустить `kg_server_sdk.py` в окружении с пакетом `mcp` 2.x и пройти проверку: какие пункты отличаются и почему.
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

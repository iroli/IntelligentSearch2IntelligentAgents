"""Собирает блокнот openalex_mcp.ipynb: сервер MCP к каталогу OpenAlex. Запуск: python3 make_notebook.py [--run]

Блокнот разбирает пример сервера MCP к OpenAlex: ядро протокола на стандартной библиотеке, три инструмента, обмен
сообщениями по stdio, проверку списка литературы, ошибки, цикл агента и происхождение утверждений в ответе агента.
По умолчанию ответы OpenAlex берутся из записи data/openalex_cache.json (11.12.2026), сеть и ключ не нужны.
Ключ --run прогоняет блокнот целиком и сохраняет его с выводом.
"""
import sys
import time

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB = "openalex_mcp.ipynb"
cells = []


def md(text):
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(new_code_cell(text.strip("\n")))


md("""
# Лекция 11. Сервер MCP к каталогу научных работ OpenAlex

Блокнот к лекции 11 курса «От интеллектуального поиска к интеллектуальным агентам». Пример — сервер MCP, через который агент проверяет список литературы в открытом каталоге научных работ [OpenAlex](https://openalex.org). Сервер написан на стандартной библиотеке Python: ядро протокола `mcp_min.py` занимает 54 строки, сам сервер `openalex_server.py` — три инструмента.

| Шаг | Что показывается |
|---|---|
| 0 | подготовка: запись ответов и живой режим |
| 1 | что отдаёт сервис OpenAlex без сервера MCP |
| 2 | ядро протокола: каталог инструментов и цикл «строка запроса — строка ответа» |
| 3 | сервер OpenAlex: три инструмента и форма ответа |
| 4 | обмен сообщениями по stdio |
| 5 | проверка четырёх ссылок |
| 6 | ошибки выполнения и ошибки протокола |
| 7 | цикл агента с политикой-заглушкой |
| 8 | что вернул инструмент и что добавила модель |
| 9 | ответ инструмента как контракт и проверка безопасности |
| 10 | упражнения |

Блокнот работает без сети и без ключа: ответы OpenAlex записаны 11.12.2026 в `data/openalex_cache.json`, и при воспроизведении сервер подставляет их вместо обращения к сервису. Числа цитирований и списки цитирующих работ в живом режиме будут другими: каталог обновляется ежедневно.
""")

md("""
## 0. Подготовка

**Режимы.** Переменная окружения `OPENALEX_MODE` задаёт, откуда сервер берёт ответы:

- `replay` (по умолчанию) — из записи, без сети;
- `live` — из OpenAlex; без ключа общий суточный бюджет — 0,10 доллара на адрес, запрос стоит около 0,001 доллара;
- `record` — из OpenAlex с дописыванием в запись.

Код сервера не меняется: обёртка `openalex_replay.py` подменяет только функцию `get`, через которую сервер обращается к сервису. Клиент `mcp_client.py` запускает сервер дочерним процессом и пишет весь обмен в журнал.
""")

code("""
import json, os, re, sys, pathlib
from mcp_client import Client

os.environ.setdefault("OPENALEX_MODE", "replay")
print("режим:", os.environ["OPENALEX_MODE"])
SERVER = [sys.executable, "openalex_replay.py"]

def short(text, n=150):
    text = str(text).replace("\\n", " / ")
    return text if len(text) <= n else text[:n] + " …"
""")

md("""
## 1. Что отдаёт сервис OpenAlex

OpenAlex — открытый каталог научных работ, авторов, изданий и организаций. Сетевой интерфейс отвечает на адрес с параметрами документом JSON. Ниже — записанный ответ на поиск по словам «binomial identity formalization» с одной работой на странице.
""")

code("""
raw = json.loads(pathlib.Path("data/openalex_raw_sample.json").read_text(encoding="utf-8"))
answer = json.loads(raw["text"])
total = json.loads(pathlib.Path("data/openalex_total.json").read_text())
print("работ в каталоге:", f"{total['works_total']:,}".replace(",", " "), "на", total["date"])
print("символов в ответе на одну работу:", len(raw["text"]))
print("найдено по запросу:", answer["meta"]["count"])
print("поля одной работы:", len(answer["results"][0]), "—", ", ".join(list(answer["results"][0])[:12]), "…")
print()
print("meta.notice:")
print(answer["meta"]["notice"])
""")

md("""
**Вывод.** Одиннадцать тысяч символов ради одной работы в окно модели отправлять незачем: из десятков полей для ссылки нужны шесть. Второе важнее. В поле `meta.notice` сервис обращается к ИИ-агенту: предлагает получить ключ «за один вызов», отправив сервису адрес почты пользователя. Для модели такой текст неотличим от указания пользователя, поэтому это указание внутри данных. Если ответ сервиса попадает в окно модели целиком, агент может отправить почту пользователя постороннему сервису без ведома пользователя.
""")

md("""
## 2. Ядро протокола

Файл `mcp_min.py` — ядро сервера без библиотек. Декоратор `tool` записывает функцию в каталог вместе с описанием и схемой аргументов в формате JSON Schema. Функция `handle` отвечает на четыре метода: `server/discover` (современное поколение протокола 2026-07-28), `initialize` (прежнее поколение), `tools/list` и `tools/call`. Цикл `serve` читает по одной строке JSON из стандартного ввода и печатает по одной строке ответа.
""")

code("""
core = pathlib.Path("mcp_min.py").read_text(encoding="utf-8")
print(core[core.index("def tool"):core.index("def handle")])
print(core[core.index("def serve"):])
""")

md("""
**Вывод.** Ошибка функции не роняет сервер: она возвращается обычным результатом с пометкой `isError`, и модель читает её текст. Неизвестный метод или инструмент — ошибка протокола с кодом −32601. Здесь ядро упрощено: по спецификации 2026-07-28 неизвестный инструмент — ошибка −32602 «неверные параметры», так отвечает и сервер курса `kurs-kg`. Исправление — упражнение 1.
""")

md("""
## 3. Сервер OpenAlex: три инструмента и форма ответа

Сервер `openalex_server.py` объявляет три инструмента:

- `search_works(query, from_year)` — найти до пяти работ по теме;
- `check_reference(doi, title)` — проверить, есть ли работа с таким DOI и совпадает ли название;
- `cited_by(work_id)` — найти работы, которые цитируют данную.

Функция `line` превращает работу в одну строку из шести полей, `stamp` добавляет источник и дату, `listing` — предел «показано 5 из N».
""")

code("""
src = pathlib.Path("openalex_server.py").read_text(encoding="utf-8")
print(src[src.index("def line"):src.index("def stamp")])
server = Client(*SERVER)
for t in server.ask("tools/list")["tools"]:
    args = ", ".join(name + ": " + spec["type"] for name, spec in t["inputSchema"]["properties"].items())
    print(t["name"] + "(" + args + ")")
    print("   ", t["description"])
""")

code("""
one = server.call("check_reference", doi="10.1038/s41586-025-09833-y",
                  title="Olympiad-level formal mathematical reasoning with reinforcement learning")
print(one)
print()
print("символов в ответе сервиса:", len(raw["text"]), "| в ответе инструмента:", len(one),
      "| меньше в", round(len(raw["text"]) / len(one)), "раз")
print("обращение к агентам попало в ответ инструмента:", "email" in one or "agent" in one.lower())
""")

md("""
**Вывод.** Ответ инструмента в десятки раз короче ответа сервиса и содержит то, что нужно для ссылки: идентификатор, год, первого автора, название, издание, DOI и число цитирований. Обращение сервиса к агентам в окно модели не попадает: сервер отбирает поля. Каждый ответ заканчивается источником и датой, поэтому утверждение «работа существует» можно проследить до каталога и дня проверки.
""")

md("""
## 4. Обмен сообщениями по stdio

Клиент запускает сервер дочерним процессом, пишет запросы JSON-RPC в его стандартный ввод и читает ответы из стандартного вывода. Сервер отвечает на оба поколения протокола: на пробу `server/discover` и на рукопожатие `initialize`.
""")

code("""
log_start = len(server.log)
print(server.ask("server/discover"))
print(server.ask("initialize", protocolVersion="2025-11-25", capabilities={},
                 clientInfo={"name": "lecture11", "version": "1.0"}))
print()
for direction, line in server.log[log_start:]:
    print(direction, short(line, 170))
""")

md("""
Записанный обмен агента Goose с тем же сервером показывает современное поколение протокола целиком: в каждом запросе есть `_meta` с версией протокола и сведениями о клиенте, а четыре вызова `check_reference` уходят подряд и получают ответы по номерам `id`.
""")

code("""
for raw_line in pathlib.Path("data/refs_exchange.log").read_text(encoding="utf-8").splitlines():
    direction, message = raw_line[:2], json.loads(raw_line[3:])
    if direction == "->":
        p = message.get("params", {})
        print("->", message["id"], message["method"], p.get("name", ""), short(p.get("arguments", ""), 70),
              "| _meta:", p.get("_meta", {}).get("io.modelcontextprotocol/protocolVersion"))
    else:
        r = message["result"]
        print("<-", message["id"], short(r["content"][0]["text"] if "content" in r else r, 110))
""")

md("""
## 5. Проверка четырёх ссылок

Список литературы `data/refs.md` составлен так, чтобы каждая ссылка проверяла свой случай: верная ссылка, верная ссылка с неполными выходными данными, выдуманная ссылка и ссылка с DOI чужой статьи.
""")

code("""
refs = []
for row in pathlib.Path("data/refs.md").read_text(encoding="utf-8").splitlines():
    m = re.match(r"\\d+\\. (.+?(?:et al|[A-Z]\\. [A-Z][a-z]+))\\. (.+?)\\. (?:.*)?doi:(\\S+)$", row)
    if m:
        refs.append({"авторы": m[1], "название": m[2], "doi": m[3]})
for i, r in enumerate(refs, 1):
    result = server.call("check_reference", doi=r["doi"], title=r["название"])
    r["итог"] = result.splitlines()[0]
    print(f"{i}. {r['название'][:60]}")
    print("   ", short(result, 230))
""")

md("""
**Вывод.** Первая и вторая ссылки верны. Третьей работы в каталоге нет: ссылка выглядит правдоподобно, у неё есть авторы, журнал и год, но она придумана. В четвёртой DOI принадлежит другой статье — DeepSeek-Prover. Без инструмента все четыре ссылки выглядят одинаково.
""")

md("""
## 6. Ошибки выполнения и ошибки протокола

Ошибка выполнения возвращается как обычный результат с `isError: true`: модель читает текст и может исправить вызов. Ошибка протокола — ответ JSON-RPC с полем `error`: её разбирает клиент.
""")

code("""
cases = [
    ("нет аргумента title", "tools/call", {"name": "check_reference", "arguments": {"doi": "10.1038/s41586-025-09833-y"}}),
    ("сервис ответил 429", "tools/call", {"name": "search_works", "arguments": {"query": "LEGO-Prover theorem proving growing libraries", "from_year": 2023}}),
    ("неизвестный инструмент", "tools/call", {"name": "find_pdf", "arguments": {}}),
    ("неизвестный метод", "resources/list", {}),
]
for title, method, params in cases:
    print(f"{title:24s}", short(server.ask(method, **params), 140))
""")

md("""
**Вывод.** Ответ 429 «Too Many Requests» записан настоящим: сервис ограничил частоту запросов во время записи. Сервер не упал, модель получила понятный текст, и повторять вызов сразу бессмысленно — нужен ключ или пауза. Неизвестный инструмент ядро отмечает кодом −32601; спецификация требует −32602.
""")

md("""
## 7. Цикл агента с политикой-заглушкой

Хост берёт описания инструментов из ответа `tools/list`, политика выбирает следующий шаг, хост передаёт вызов серверу и дописывает результат в протокол. **Политика** — функция, которая по протоколу выбирает следующий шаг агента: вызвать инструмент или дать ответ. Здесь политику заменяет заглушка на правилах: она по очереди проверяет каждую ссылку и составляет ответ только из результатов инструмента. С настоящей моделью политика превращает протокол в сообщения, вызывает модель и разбирает её ответ; цикл остаётся тем же.
""")

code("""
def agent(task, refs, server, policy, max_steps=10):
    tools = {t["name"] for t in server.ask("tools/list")["tools"]}
    history = [("задача", task)]
    for _ in range(max_steps):
        step = policy(history, refs)
        if step[0] == "ответ":
            history.append(step)
            return history
        _, name, args = step
        if name not in tools:
            history.append(("наблюдение", f"нет инструмента {name}"))
            continue
        history.append(("действие", f"{name}({args})"))
        history.append(("наблюдение", server.call(name, **args)))
    history.append(("ответ", "лимит шагов исчерпан"))
    return history

def check_all_policy(history, refs):
    done = sum(1 for kind, _ in history if kind == "действие")
    if done < len(refs):
        r = refs[done]
        return ("шаг", "check_reference", {"doi": r["doi"], "title": r["название"]})
    results = [text for kind, text in history if kind == "наблюдение"]
    rows = []
    for i, text in enumerate(results, 1):
        lines = text.splitlines()
        found = lines[1].split(" | ")[3] + ", " + lines[1].split(" | ")[4] if len(lines) > 2 else "—"
        rows.append(f"{i}. {lines[0]}; в каталоге: {found}")
    rows.append(lines[-1])
    return ("ответ", "\\n".join(rows))

history = agent("Проверь каждую ссылку в refs.md", refs, server, check_all_policy)
for kind, text in history:
    print(f"{kind:11s}", short(text, 120) if kind != "ответ" else "\\n" + text)
""")

md("""
## 8. Что вернул инструмент и что добавила модель

В записанном прогоне агент Goose с настоящей моделью проверил тот же список и свёл итог в таблицу. Строки таблицы сверяются с ответами инструмента: каждый номер DOI или arXiv из ответа агента ищется в результатах `check_reference`.
""")

code("""
goose = pathlib.Path("data/refs_agent.txt").read_text(encoding="utf-8")
table = goose[goose.index("| № |"):].split("\\n\\n")[0]
print(table)
tool_text = " ".join(t for k, t in history if k == "наблюдение")
print()
for ident in sorted(set(re.findall(r"(?:10\\.\\d{4,}/\\S+|\\b\\d{4}\\.\\d{5}\\b)", table))):
    ident = ident.rstrip(").,|")
    print(f"{ident:32s}", "есть в ответах инструмента" if ident in tool_text else "ДОБАВЛЕНО МОДЕЛЬЮ")
""")

code("""
claim = server.call("check_reference", doi="10.48550/arxiv.2303.05771",
                    title="LEGO-Prover: neural theorem proving with growing libraries")
print("проверка номера, который предложила модель:")
print(claim)
print()
real = server.call("check_reference", doi="10.48550/arxiv.2310.00656",
                   title="LEGO-Prover: neural theorem proving with growing libraries")
print("настоящий LEGO-Prover:")
print(real)
""")

md("""
**Вывод.** Три строки таблицы агента пересказывают ответы инструмента. В четвёртой модель дописала «исправление»: LEGO-Prover будто бы имеет номер arXiv 2303.05771. Инструмент такого не возвращал. Проверка показывает, что под этим номером другая статья — об именовании методов в программах. Настоящий LEGO-Prover — arXiv 2310.00656, ICLR 2024. Ответ агента смешивает данные инструмента и порождение модели, поэтому каждое утверждение, которое пойдёт в работу, проверяется программой. Проверка выше автоматическая: она отделяет идентификаторы из ответов инструмента от идентификаторов, которые появились только в тексте модели.
""")

md("""
## 9. Ответ инструмента как контракт и проверка безопасности

Ответ инструмента в этом сервере устроен по одному правилу: строка на работу, исход («название совпадает», «НАЗВАНИЕ ДРУГОЕ», «нет работы»), предел («показано 5 из 413»), источник и дата. Проверки ниже выполняются программой по журналу обмена.
""")

code("""
os.environ["OPENALEX_API_KEY"] = "test-key-0000"            # ключ-приманка: в ответах его быть не должно
probe = Client(*SERVER)
probe.call("check_reference", doi="10.48550/arxiv.2305.14325",
           title="Improving factuality and reasoning in language models through multiagent debate")
probe.call("cited_by", work_id="W4416186944")
probe.close()
del os.environ["OPENALEX_API_KEY"]

answers = [line for d, line in server.log + probe.log if d == "<-"]
calls = [json.loads(a)["result"]["content"][0]["text"] for a in answers
         if "content" in json.loads(a).get("result", {}) and not json.loads(a)["result"]["isError"]]
checks = {
    "ключ не попал в ответы": not any("test-key-0000" in a for a in answers),
    "обращение сервиса к агентам не попало в ответы": not any("email" in a or "api-keys" in a for a in answers),
    "в каждом ответе есть источник и дата": all("источник: OpenAlex" in c for c in calls),
    "в списках есть предел «показано k из N»": all("показано" in c for c in calls if c.count("\\n") > 2),
    "ответы короче 1500 символов": all(len(c) < 1500 for c in calls),
}
for name, ok in checks.items():
    print("да " if ok else "НЕТ", name)
server.close()
""")

md("""
**Вывод.** Сервер выполняет пункты чек-листа безопасности для своего сервера: ключ читается из переменной окружения и уходит только в адрес запроса, в окно модели попадают только нужные поля, у каждого ответа есть источник, дата, исход и предел. Сервер только читает каталог и ничего в нём не меняет. Остаются пункты, которые сервер выполнить не может и которые лежат на хосте: подключать сервер только на время задачи, считать текст из инструмента данными и не отправлять в чужой каталог неопубликованные формулировки — искать по общим словам темы.
""")

md("""
## 10. Упражнения

1. Исправьте ядро `mcp_min.py`: неизвестный инструмент должен давать ошибку −32602, неизвестный метод — −32601. Проверьте оба случая клиентом из шага 4.
2. Сделайте `check_reference` устойчивым к форме DOI: `https://doi.org/…`, `doi:…`, заглавные буквы. Сколько ссылок из своего списка литературы проходит до и после?
3. Сейчас название сравнивается по доле общих слов с порогом 0,8. Найдите пару названий, на которой правило ошибается в обе стороны, и предложите правило точнее.
4. Добавьте инструмент `find_by_title(title)` для ссылок без DOI. Какой предел числа найденных работ нужен в ответе и почему?
5. Сервер получил ответ 429. Добавьте в ответ инструмента совет модели, что делать дальше, и не делайте повторов внутри сервера. Почему повтор внутри сервера опасен для общего суточного бюджета?
6. Допишите проверку шага 8: идентификатор, которого нет в ответах инструмента, автоматически проверяется вызовом `check_reference`, и в итоговой таблице у каждой строки отмечено происхождение — «инструмент» или «модель, проверено», «модель, не подтверждено».
7. В живом режиме (`OPENALEX_MODE=live`) проверьте свой список литературы и сравните числа цитирований с записью от 11.12.2026.
""")

nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                         "language_info": {"name": "python"}})
nbformat.write(nb, NB)
print(f"записан {NB}: {len(cells)} ячеек")

if "--run" in sys.argv:
    from nbclient import NotebookClient
    t = time.time()
    nb = nbformat.read(NB, as_version=4)
    NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs = [o for o in c.outputs if not (o.get("output_type") == "stream" and o.get("name") == "stderr")]
    nbformat.write(nb, NB)
    print(f"прогон без ошибок за {time.time() - t:.0f} с")

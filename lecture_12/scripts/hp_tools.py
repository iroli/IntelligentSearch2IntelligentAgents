#!/usr/bin/env python3
"""Инструменты, ресурсы и шаблоны запросов сервера MCP практикума 3 над миром книг о Гарри Поттере.

Сервер протокола — scripts/kg_server.py из лекции 11 (стандартная библиотека, оба поколения протокола, stdio и HTTP):
    python3 scripts/kg_server.py --module hp_tools

Данные: русская «Гарри Поттер вики» (CC BY-SA 3.0), граф знаний data/hp_graph.ttl и выводы Pellet data/hp_inferred.ttl,
фрагменты текста data/passages.jsonl. Поиск — scripts/hp_search.py.
Связь вызовов держит идентификатор trace: первый вызов без trace получает новый, следующие передают его,
и verify_answer сверяет ссылки ответа с результатами именно этого протокола вызовов.
Ничего не печатает в stdout: stdout сервера принадлежит протоколу.
"""
import contextlib
import json
import re
import sys
import threading
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
with contextlib.redirect_stdout(sys.stderr):
    import hp_search as S                        # noqa: E402

SERVER_NAME = "hp-kg"
SERVER_VERSION = "1.0"
INSTRUCTIONS = ("Граф знаний и тексты о мире книг о Гарри Поттере (русская вики, имена по переводу «Росмэн»). "
                "Факты о персонажах, факультетах, семьях и организациях бери из get_entity, sparql_query и find_path; "
                "события и подробности — из search; состав главы — из chapter_info. Передавай trace из первого "
                "результата во все следующие вызовы. Номера фрагментов ставь в квадратных скобках, например "
                "[Глава_1_01#3]. Перед ответом вызови verify_answer.")
LIMIT_MAX = 100
UPDATE_WORDS = re.compile(r"(?i)\b(INSERT|DELETE|LOAD|CLEAR|DROP|CREATE|ADD|MOVE|COPY|WITH)\b")
SERVICE_WORD = re.compile(r"(?i)\bSERVICE\b")
CITE = re.compile(r"\[([^\[\]]+?#\d+)\]")

_traces, _counter, _lock = {}, [0], threading.Lock()


class ToolError(Exception):
    """Ошибка выполнения инструмента: текст уходит модели с isError=true."""


TRACE_PROP = {"type": "string", "description": "идентификатор протокола вызовов из прошлого результата; в первом вызове не передаётся"}
READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
OBJ = {"type": "object"}

TOOLS = [
    {"name": "search", "title": "Поиск фрагментов",
     "description": ("Поиск фрагментов текста о мире книг о Гарри Поттере: пересказы глав и статьи вики. "
                     "Режимы: hybrid (по умолчанию, слова + смысл + граф), words, vector, graph. "
                     "Вызывать для вопросов о событиях, описаниях и подробностях. Возвращает номер фрагмента, "
                     "заголовок, раздел, текст и адрес источника."),
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "вопрос или ключевые слова на русском"},
         "mode": {"type": "string", "enum": ["hybrid", "words", "vector", "graph"], "description": "канал поиска"},
         "k": {"type": "integer", "minimum": 1, "maximum": 10, "description": "сколько фрагментов вернуть, по умолчанию 5"},
         "trace": TRACE_PROP}, "required": ["query"], "additionalProperties": False},
     "outputSchema": OBJ, "annotations": READ_ONLY},
    {"name": "get_entity", "title": "Факты о сущности",
     "description": ("Факты из графа знаний о персонаже, месте, предмете, организации, заклинании: класс, факультет, "
                     "родители, супруг, организации, статус крови, выведенные машиной вывода классы, первая глава. "
                     "name — имя по-русски («Северус Снегг», «Хогвартс») или идентификатор."),
     "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "trace": TRACE_PROP},
                     "required": ["name"], "additionalProperties": False},
     "outputSchema": OBJ, "annotations": READ_ONLY},
    {"name": "sparql_query", "title": "Запрос SPARQL к графу",
     "description": ("Запрос SELECT или ASK к графу знаний. Префикс hp: <http://kurs.vmk.msu/hp#> подставляется сам. "
                     "Классы: hp:Персонаж, hp:Факультет, hp:Организация, hp:Глава, hp:Роман, hp:Гриффиндорец, "
                     "hp:ПожирательСмерти. Свойства: hp:учился_на_факультете, hp:родитель, hp:супруг, hp:член_организации, "
                     "hp:действует_в, hp:глава_романа, hp:номер, rdfs:label. Схема — ресурс hp://graph/schema. "
                     "Изменения графа и SERVICE запрещены."),
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": LIMIT_MAX},
         "trace": TRACE_PROP}, "required": ["query"], "additionalProperties": False},
     "outputSchema": OBJ, "annotations": READ_ONLY},
    {"name": "find_path", "title": "Связь двух сущностей",
     "description": "Кратчайшая цепочка связей в графе между двумя сущностями, например между Драко Малфоем и Северусом Снеггом.",
     "inputSchema": {"type": "object", "properties": {"source": {"type": "string"}, "target": {"type": "string"},
                                                      "trace": TRACE_PROP},
                     "required": ["source", "target"], "additionalProperties": False},
     "outputSchema": OBJ, "annotations": READ_ONLY},
    {"name": "chapter_info", "title": "Состав главы",
     "description": "Название главы, действующие и упомянутые персонажи и номера фрагментов пересказа. book — номер романа 1–7, number — номер главы.",
     "inputSchema": {"type": "object", "properties": {"book": {"type": "integer", "minimum": 1, "maximum": 7},
                                                      "number": {"type": "integer", "minimum": 1, "maximum": 38},
                                                      "trace": TRACE_PROP},
                     "required": ["book", "number"], "additionalProperties": False},
     "outputSchema": OBJ, "annotations": READ_ONLY},
    {"name": "verify_answer", "title": "Проверка ответа",
     "description": ("Проверка ответа перед отправкой пользователю: каждый номер фрагмента в квадратных скобках должен "
                     "быть получен в этом протоколе вызовов, а сущности ответа — встречаться в найденном. "
                     "Ответ без данных: «В данных ответа нет»."),
     "inputSchema": {"type": "object", "properties": {"answer": {"type": "string"}, "trace": {"type": "string"}},
                     "required": ["answer", "trace"], "additionalProperties": False},
     "outputSchema": OBJ, "annotations": READ_ONLY},
]
TOOL_BY_NAME = {t["name"]: t for t in TOOLS}


def _trace(trace):
    with _lock:
        if trace:
            if trace not in _traces:
                raise ToolError(f"неизвестный trace {trace}: начните с вызова без trace и передавайте полученный")
            return trace
        _counter[0] += 1
        t = f"t-{_counter[0]:04d}"
        _traces[t] = []
        return t


def _log(trace, name, args, result):
    with _lock:
        _traces[trace].append((name, args, result))


def reset_traces():
    with _lock:
        _traces.clear()
        _counter[0] = 0


def validate(name, args):
    schema = TOOL_BY_NAME[name]["inputSchema"]
    props, req = schema["properties"], schema.get("required", [])
    if not isinstance(args, dict):
        raise ToolError("аргументы должны быть объектом JSON")
    extra = [k for k in args if k not in props]
    if extra:
        raise ToolError(f"лишние аргументы {', '.join(extra)}; допустимы: {', '.join(props)}")
    missing = [k for k in req if k not in args or args[k] in (None, "")]
    if missing:
        raise ToolError(f"не хватает аргументов: {', '.join(missing)}")
    for k, v in list(args.items()):
        p = props[k]
        if p.get("type") == "integer":
            if isinstance(v, str) and v.strip().isdigit():
                args[k] = v = int(v)
            if isinstance(v, bool) or not isinstance(v, int):
                raise ToolError(f"{k} должен быть целым числом")
            if v < p.get("minimum", v) or v > p.get("maximum", v):
                raise ToolError(f"{k} должен быть от {p.get('minimum')} до {p.get('maximum')}")
        if p.get("type") == "string" and not isinstance(v, str):
            raise ToolError(f"{k} должен быть строкой")
        if "enum" in p and v not in p["enum"]:
            raise ToolError(f"{k} принимает значения: {', '.join(p['enum'])}")
    return args


def resolve(name):
    """Имя или идентификатор в идентификатор сущности; ToolError с похожими вариантами, если не найдено."""
    st = S._load()
    if name in st["entities"]:
        return name
    key = name.strip().replace(" ", "_")
    if key in st["entities"]:
        return key
    for e in st["entities"].values():
        if name.strip().lower() in [e["title"].lower()] + [a.lower() for a in e["aliases"]]:
            return e["id"]
    found = S.link_entities(name)
    if found:
        return found[0]
    raise ToolError(f"сущность «{name}» не найдена; попробуйте search или другое написание имени (перевод «Росмэн»)")


def t_search(query, mode="hybrid", k=5, trace=None):
    tr = _trace(trace)
    if mode == "vector" and not S._model():
        raise ToolError("векторный канал недоступен: нет векторов или модели; используйте hybrid или words")
    res = S.search(query, mode=mode, k=k)
    for r in res:
        r["текст"] = r["текст"][:900]
    _log(tr, "search", {"query": query}, res)
    return {"trace": tr, "режим": mode, "результаты": res}


def t_get_entity(name, trace=None):
    tr = _trace(trace)
    r = S.entity(resolve(name))
    _log(tr, "get_entity", {"name": name}, r)
    return dict({"trace": tr}, **r)


def _vocab():
    st = S._load()
    if "vocab" not in st:
        g = S.graph()
        st["vocab"] = {str(x).split("#")[-1] for t in g for x in t if str(x).startswith(S.HPNS)}
    return st["vocab"]


def t_sparql_query(query, limit=20, trace=None):
    tr = _trace(trace)
    body = re.sub(r"(?m)#.*$", "", query)
    body = re.sub(r"<[^>]*>", "<>", body)
    body = re.sub(r'"[^"]*"', '""', body)
    if UPDATE_WORDS.search(body):
        raise ToolError("запрос изменяет граф: разрешены только SELECT и ASK")
    if SERVICE_WORD.search(body):
        raise ToolError("SERVICE запрещён: сервер не обращается к чужим точкам доступа")
    unknown = sorted(set(re.findall(r"\bhp:([\w\-]+)", body)) - _vocab())
    if unknown:
        raise ToolError("в графе нет имён " + ", ".join("hp:" + u for u in unknown[:8]) +
                        ". Схема графа — ресурс hp://graph/schema; имена сущностей пишутся через подчёркивание: hp:Гарри_Поттер")
    try:
        rows = S.sparql(query, limit=min(int(limit), LIMIT_MAX))
    except Exception as e:
        raise ToolError(f"ошибка запроса: {str(e)[:200]}")
    r = {"строк": len(rows), "строки": rows}
    _log(tr, "sparql_query", {"query": query}, r)
    return dict({"trace": tr}, **r)


def t_find_path(source, target, trace=None):
    tr = _trace(trace)
    a, b = resolve(source), resolve(target)
    p = S.path(a, b)
    r = {"от": S._load()["entities"][a]["title"], "до": S._load()["entities"][b]["title"],
         "цепочка": [{"кто": x, "связь": y, "с кем": z} for x, y, z in p] if p else [], "найдена": bool(p)}
    _log(tr, "find_path", {"source": source, "target": target}, r)
    return dict({"trace": tr}, **r)


def t_chapter_info(book, number, trace=None):
    tr = _trace(trace)
    r = S.chapter(book, number)
    if not r:
        raise ToolError(f"в романе {book} нет главы {number}")
    _log(tr, "chapter_info", {"book": book, "number": number}, r)
    return dict({"trace": tr}, **r)


def t_verify_answer(answer, trace):
    """Проверка ответа по протоколу вызовов: ссылки взяты из найденного, сущности ответа встречались в результатах."""
    tr = _trace(trace)
    with _lock:
        results = list(_traces[tr])
    seen_text = json.dumps([r for _, _, r in results], ensure_ascii=False)
    got = set(re.findall(r'"фрагмент": "([^"]+)"', seen_text)) | set(re.findall(r'"(Глава_\d_\d\d#\d+)"', seen_text))
    if re.search(r"(?i)в данных ответа нет", answer):
        return {"trace": tr, "итог": "отказ", "замечания": []}
    cites = CITE.findall(answer)
    notes = []
    if not results:
        notes.append("в протоколе нет ни одного вызова инструментов: ответ ничем не обоснован")
    bad = [c for c in cites if c not in got]
    if bad:
        notes.append("номера фрагментов не встречались в результатах этого протокола: " + ", ".join(bad))
    facts_only = all(n in ("get_entity", "sparql_query", "find_path", "chapter_info") for n, _, _ in results) and results
    if not cites and not facts_only:
        notes.append("в ответе нет ссылок на фрагменты в квадратных скобках")
    st = S._load()
    seen_stems = set(st["pipe"](seen_text))

    def grounded(e):
        """Самая длинная основа имени или синонима встречается в найденном: «Снегг» в «Северусом Снеггом»."""
        for name in [st["entities"][e]["title"]] + st["entities"][e]["aliases"]:
            stems = st["pipe"](name)
            if stems and max(stems, key=len) in seen_stems:
                return True
        return False
    missing = [st["entities"][e]["title"] for e in S.link_entities(answer, limit=8) if not grounded(e)]
    if missing:
        notes.append("сущности ответа не встречались в найденном: " + ", ".join(missing))
    contradictions = check_claims(answer)
    for c in contradictions:
        notes.append(f"утверждение противоречит графу: «{c['утверждение']}»; по графу: «{c['по_графу']}»")
    return {"trace": tr, "итог": "принят" if not notes else "отклонён", "ссылки": cites, "замечания": notes,
            "противоречия": contradictions}


HOUSES = ["Гриффиндор", "Слизерин", "Когтевран", "Пуффендуй"]


def check_claims(answer):
    """Сверка утверждений ответа с графом (лекция 8, проверка утверждений): факультет и родители персонажа.
    Утверждение ищется по шаблону: «X … факультет(е): Y», «родители X — A и B», «X — родитель: A, B».
    Возвращает противоречия: утверждение ответа и то, что записано в графе."""
    st = S._load()
    person = lambda t: [e for e in S.link_entities(t, limit=6) if st["entities"][e]["type"] == "Персонаж"]  # noqa: E731
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", answer):
        m = re.search(r"(?i)факультет\w*\s*[:—-]?\s*([А-ЯЁ][а-яё]+)", sent)
        if m and m.group(1) in HOUSES:
            subj = person(sent[:m.start()])
            if subj:
                fact = S.sparql(f"SELECT ?h WHERE {{ hp:{subj[0]} hp:учился_на_факультете ?h }}")
                if fact and fact[0][0] != m.group(1):
                    out.append({"утверждение": m.group(1), "по_графу": fact[0][0], "персонаж": st["entities"][subj[0]]["title"]})
        m = re.search(r"(?i)родител\w*\s*([^:—;.]*?)\s*[:—-]\s*([^;.]+)", sent)
        if m:
            subj = person(sent[:m.start()]) or person(m.group(1))
            claimed = [e for e in person(m.group(2)) if not subj or e != subj[0]]
            if subj and claimed:
                par = {r[0] for r in S.sparql(f"SELECT ?n WHERE {{ hp:{subj[0]} hp:родитель ?p . ?p rdfs:label ?n }}")}
                wrong = [st["entities"][c]["title"] for c in claimed if par and st["entities"][c]["title"] not in par]
                if wrong:
                    out.append({"утверждение": wrong[0], "по_графу": " и ".join(sorted(par)), "персонаж": st["entities"][subj[0]]["title"]})
    return out


IMPL = {"search": t_search, "get_entity": t_get_entity, "sparql_query": t_sparql_query, "find_path": t_find_path,
        "chapter_info": t_chapter_info, "verify_answer": t_verify_answer}


def call_tool(name, args):
    """(структурированный результат, признак ошибки). Неизвестное имя — KeyError: сервер отвечает −32602."""
    if name not in IMPL:
        raise KeyError(name)
    try:
        args = validate(name, dict(args or {}))
        with contextlib.redirect_stdout(sys.stderr):
            return IMPL[name](**args), False
    except ToolError as e:
        return {"ошибка": str(e)}, True
    except Exception as e:
        return {"ошибка": f"{type(e).__name__}: {str(e)[:200]}"}, True


def tool_result(structured, is_error):
    text = json.dumps(structured, ensure_ascii=False)
    res = {"content": [{"type": "text", "text": text}], "isError": is_error}
    if not is_error:
        res["structuredContent"] = structured
    return res


# ---------------------------------------------------------------- ресурсы
def _schema_text():
    q_c = "SELECT ?c (COUNT(?x) AS ?n) WHERE { ?x a ?c . FILTER(STRSTARTS(STR(?c), STR(hp:))) } GROUP BY ?c ORDER BY DESC(?n)"
    q_p = "SELECT ?p (COUNT(*) AS ?n) WHERE { ?s ?p ?o . FILTER(STRSTARTS(STR(?p), STR(hp:))) } GROUP BY ?p ORDER BY DESC(?n)"
    g = S.graph()
    pre = f"PREFIX hp: <{S.HPNS}>\n"
    classes = [(str(r[0]).split("#")[-1], int(r[1])) for r in g.query(pre + q_c)]
    props = [(str(r[0]).split("#")[-1], int(r[1])) for r in g.query(pre + q_p)]
    lines = ["# Схема графа знаний о мире книг о Гарри Поттере", "", f"Префикс: `PREFIX hp: <{S.HPNS}>`", "",
             "Имена сущностей — идентификаторы с подчёркиванием: hp:Гарри_Поттер, hp:Гриффиндор, hp:Орден_Феникса.", "",
             "## Классы и число экземпляров (с выводом)", ""] + [f"- hp:{c} — {n}" for c, n in classes] + \
            ["", "## Свойства и число троек", ""] + [f"- hp:{p} — {n}" for p, n in props] + \
            ["", "## Пример", "", "```sparql",
             "SELECT ?имя WHERE { ?x a hp:Гриффиндорец , hp:ЧленОрденаФеникса ; rdfs:label ?имя }", "```"]
    return "\n".join(lines)


def _books_text():
    st = S._load()
    lines = ["# Романы и главы", ""]
    for b in st["books"]:
        lines += ["", f"## {b['number']}. {b['title']} ({b['year']})", ""]
        lines += [f"- {c['number']}. {c['title']}" for c in st["chapters"] if c["book"] == b["id"]]
    return "\n".join(lines)


RESOURCES = [
    {"uri": "hp://graph/schema", "name": "graph-schema", "title": "Схема графа знаний",
     "description": "классы, свойства и число троек графа о мире книг", "mimeType": "text/markdown"},
    {"uri": "hp://books", "name": "books", "title": "Романы и главы",
     "description": "семь романов и названия 199 глав", "mimeType": "text/markdown"},
]
RESOURCE_TEMPLATES = [
    {"uriTemplate": "hp://entity/{id}", "name": "entity", "title": "Сущность",
     "description": "факты о сущности по идентификатору, например hp://entity/Гарри_Поттер", "mimeType": "application/json"},
]


def read_resource(uri):
    if uri == "hp://graph/schema":
        return {"uri": uri, "mimeType": "text/markdown", "text": _schema_text()}
    if uri == "hp://books":
        return {"uri": uri, "mimeType": "text/markdown", "text": _books_text()}
    m = re.fullmatch(r"hp://entity/(.+)", uri or "")
    if m and m.group(1) in S._load()["entities"]:
        return {"uri": uri, "mimeType": "application/json", "text": json.dumps(S.entity(m.group(1)), ensure_ascii=False)}
    raise KeyError(uri)


PROMPTS = [
    {"name": "hp_question", "title": "Вопрос о мире книг с проверкой",
     "description": "Вопрос о мире книг о Гарри Поттере: порядок вызовов, ссылки, проверка ответа",
     "arguments": [{"name": "question", "description": "вопрос", "required": True}]},
]


def get_prompt(name, arguments):
    if name != "hp_question":
        raise KeyError(name)
    q = (arguments or {}).get("question")
    if not q:
        raise ValueError("нужен аргумент question")
    text = (f"Вопрос: {q}\n\nПорядок работы: факты о персонажах и связях возьми из get_entity, sparql_query или find_path; "
            "события и подробности найди через search; передавай trace из первого результата во все вызовы. "
            "Ставь номера фрагментов в квадратных скобках. Перед ответом вызови verify_answer и исправь ответ по "
            "замечаниям. Если в данных ответа нет, напиши: «В данных ответа нет».")
    return {"description": "вопрос о мире книг с порядком вызовов",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}]}

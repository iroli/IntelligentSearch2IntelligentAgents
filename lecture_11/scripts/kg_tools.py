#!/usr/bin/env python3
"""Инструменты, ресурсы и шаблоны запросов сервера MCP лекции 11 над графом знаний редактора.

Общая часть двух серверов с одинаковым поведением:
  kg_server.py      стандартная библиотека, Python 3.8+, транспорты stdio и HTTP, оба поколения протокола;
  kg_server_sdk.py  официальный SDK mcp 2.x (класс MCPServer), Python 3.10+.

Данные и функции предметной области берутся из lecture_9/agent/tools_editor.py: положение о статьях (31 запись),
журнал рецензий, онтология с машиной вывода, граф RDF. Проверка ответа взята из lecture_9/agent/verify.py.

Состояние между вызовами. Редакция 2026-07-28 убрала сеансы протокола: сервер, которому нужна связь между
вызовами, выдаёт свой идентификатор и принимает его обычным аргументом. Здесь это trace: первый вызов без trace
получает новый идентификатор, следующие вызовы передают его, и verify_answer сверяет ссылки ответа с результатами
именно этого протокола вызовов.

Ничего не печатает в stdout: stdout сервера принадлежит протоколу.
"""
import contextlib
import json
import os
import pathlib
import re
import sys
import threading
import uuid

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
P2 = ROOT.parent / "lecture_9" / "agent"
sys.path.insert(0, str(P2))
with contextlib.redirect_stdout(sys.stderr):
    import tools_editor as dom                     # noqa: E402
    from verify import check                       # noqa: E402

SERVER_NAME = "kurs-kg"
SERVER_VERSION = "1.0"
INSTRUCTIONS = ("Граф знаний редактора научного сборника: положение о подготовке и рецензировании статей "
                "(31 запись: разделы S, требования R, термины T) и журнал рецензий по восьми статьям P1–P8. "
                "Сначала найди записи через search, формулировку бери из get_record, факты о статьях — из "
                "ready_articles или sparql_query. Передавай trace из первого результата во все следующие вызовы. "
                "Номера записей и статей ставь в квадратных скобках и перед ответом вызови verify_answer.")

RRF_K = 60
LIMIT_MAX = 100
UPDATE_WORDS = re.compile(r"(?i)\b(INSERT|DELETE|LOAD|CLEAR|DROP|CREATE|ADD|MOVE|COPY|WITH)\b")
SERVICE_WORD = re.compile(r"(?i)\bSERVICE\b")

_traces = {}
_counter = [0]
_lock = threading.Lock()


class ToolError(Exception):
    """Ошибка выполнения инструмента: текст уходит модели с isError=true, чтобы она исправила вызов."""


# ---------------------------------------------------------------- описания инструментов в формате MCP
TRACE_PROP = {"type": "string", "description": "идентификатор протокола вызовов из прошлого результата; "
                                               "в первом вызове не передаётся"}
READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}

TOOLS = [
    {"name": "search",
     "title": "Поиск по положению",
     "description": ("Гибридный поиск по 31 записи положения о статьях: BM25 по словам и векторы BGE-M3, "
                     "слияние RRF. На 16 запросах выборки поиск по векторам даёт NDCG@10 = 0,92, по словам 0,75. "
                     "Возвращает номера и названия записей; формулировку даёт get_record."),
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "вопрос или ключевые слова"},
         "k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5, "description": "сколько записей вернуть"},
         "trace": TRACE_PROP}, "required": ["query"], "additionalProperties": False},
     "outputSchema": {"type": "object", "properties": {
         "trace": {"type": "string"},
         "результаты": {"type": "array", "items": {"type": "object", "properties": {
             "запись": {"type": "string"}, "название": {"type": "string"}, "rrf": {"type": "number"},
             "каналы": {"type": "array", "items": {"type": "string"}}},
             "required": ["запись", "название", "rrf", "каналы"]}}},
         "required": ["trace", "результаты"]},
     "annotations": READ_ONLY},
    {"name": "get_record",
     "title": "Запись положения",
     "description": "Полный текст записи положения по номеру: R66 (требование 6.6), S06 (раздел 6), T10 (термин).",
     "inputSchema": {"type": "object", "properties": {
         "record_id": {"type": "string", "pattern": "^[RSTrst]\\d{2}$", "description": "номер записи, например R65"},
         "trace": TRACE_PROP}, "required": ["record_id"], "additionalProperties": False},
     "outputSchema": {"type": "object", "properties": {
         "trace": {"type": "string"}, "запись": {"type": "string"}, "тип": {"type": "string"},
         "название": {"type": "string"}, "формулировка": {"type": "string"},
         "зависит_от": {"type": "array", "items": {"type": "string"}}, "источник": {"type": "string"}},
         "required": ["trace", "запись", "формулировка"]},
     "annotations": READ_ONLY},
    {"name": "sparql_query",
     "title": "Запрос SPARQL к графу",
     "description": ("Запрос SPARQL SELECT или ASK к графу онтологии журнала рецензий, префикс rv: подставляется сам. "
                     "Классы: rv:Статья, rv:Рецензия, rv:Рецензент, rv:Организация, rv:Требование, rv:Раздел, rv:Термин. "
                     "Свойства: rv:на_статью, rv:рецензент, rv:из_организации, rv:организация_авторов, rv:назначено, "
                     "rv:сдано, rv:срок, rv:ответ_авторов, rv:оценка, rv:зависит_от. Схема графа — ресурс kurs://graph/schema. "
                     "Запросы на изменение и SERVICE запрещены, не больше 100 строк."),
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "текст запроса SELECT или ASK"},
         "limit": {"type": "integer", "minimum": 1, "maximum": LIMIT_MAX, "default": 20},
         "trace": TRACE_PROP}, "required": ["query"], "additionalProperties": False},
     "outputSchema": {"type": "object", "properties": {
         "trace": {"type": "string"}, "строк": {"type": "integer"},
         "строки": {"type": "array", "items": {"type": "object"}}, "ответ": {"type": "boolean"}},
         "required": ["trace"]},
     "annotations": READ_ONLY},
    {"name": "ready_articles",
     "title": "Статьи, готовые к решению",
     "description": ("Статьи, которые машина вывода Pellet относит к классу «готовая к решению» после замыкания мира "
                     "(не меньше двух сданных рецензий по 6.1, ответ авторов по 6.5, нет нарушений 6.2), "
                     "и причины для остальных статей."),
     "inputSchema": {"type": "object", "properties": {"trace": TRACE_PROP}, "additionalProperties": False},
     "outputSchema": {"type": "object", "properties": {
         "trace": {"type": "string"}, "готовы": {"type": "array", "items": {"type": "string"}},
         "основание": {"type": "string"}, "почему_не_готовы": {"type": "object"}},
         "required": ["trace", "готовы"]},
     "annotations": READ_ONLY},
    {"name": "verify_answer",
     "title": "Проверка ответа",
     "description": ("Проверка ответа перед отправкой пользователю: каждый номер в квадратных скобках должен "
                     "встретиться в результатах вызовов с тем же trace; строка «Готовы к решению: …» сверяется "
                     "с ready_articles. Возвращает итог «принят», «отклонён» или «отказ» и замечания."),
     "inputSchema": {"type": "object", "properties": {
         "answer": {"type": "string", "description": "полный текст ответа"},
         "trace": {"type": "string", "description": "идентификатор протокола вызовов, по которому строился ответ"}},
         "required": ["answer", "trace"], "additionalProperties": False},
     "outputSchema": {"type": "object", "properties": {
         "trace": {"type": "string"}, "итог": {"type": "string", "enum": ["принят", "отклонён", "отказ"]},
         "ссылки": {"type": "array", "items": {"type": "string"}},
         "замечания": {"type": "array", "items": {"type": "string"}}},
         "required": ["trace", "итог", "замечания"]},
     "annotations": READ_ONLY},
]
TOOL_BY_NAME = {t["name"]: t for t in TOOLS}


# ---------------------------------------------------------------- протокол вызовов (trace)
def _trace(trace):
    with _lock:
        if trace:
            if trace not in _traces:
                raise ToolError(f"неизвестный trace {trace}: начните с вызова без trace и передавайте полученный")
            return trace
        _counter[0] += 1                           # номер в пределах процесса: повторный прогон даёт те же trace
        t = f"t-{_counter[0]:04d}"
        _traces[t] = []
        return t


def _log(trace, name, args, result):
    with _lock:
        _traces[trace].append((name, json.dumps(args, ensure_ascii=False), json.dumps(result, ensure_ascii=False)))


def reset_traces():
    with _lock:
        _traces.clear()
        _counter[0] = 0


# ---------------------------------------------------------------- проверка аргументов по inputSchema
def validate(name, args):
    """Проверка аргументов по inputSchema: ошибка уходит модели как ошибка выполнения (редакция 2025-11-25)."""
    schema = TOOL_BY_NAME[name]["inputSchema"]
    props, req = schema.get("properties", {}), schema.get("required", [])
    if not isinstance(args, dict):
        raise ToolError("аргументы должны быть объектом JSON")
    extra = [k for k in args if k not in props]
    if extra:
        raise ToolError(f"лишние аргументы {', '.join(extra)}; допустимы: {', '.join(props) or 'нет'}")
    missing = [k for k in req if k not in args or args[k] in (None, "")]
    if missing:
        raise ToolError(f"не хватает аргументов: {', '.join(missing)}")
    for k, v in args.items():
        p = props[k]
        if p.get("type") == "integer":
            if isinstance(v, bool) or not isinstance(v, int):
                if isinstance(v, str) and v.strip().isdigit():
                    args[k] = v = int(v)
                else:
                    raise ToolError(f"{k} должен быть целым числом")
            if "minimum" in p and v < p["minimum"] or "maximum" in p and v > p["maximum"]:
                raise ToolError(f"{k} должен быть от {p.get('minimum')} до {p.get('maximum')}")
        if p.get("type") == "string":
            if not isinstance(v, str):
                raise ToolError(f"{k} должен быть строкой")
            if "pattern" in p and not re.match(p["pattern"], v.strip()):
                raise ToolError(f"{k}={v!r} не подходит под шаблон: {p.get('description', p['pattern'])}")
    return args


# ---------------------------------------------------------------- реализация инструментов
def _vectors_allowed(query):
    return query in dom.QUERIES or os.environ.get("KG_VECTORS") == "model"


def t_search(query, k=5, trace=None):
    tr = _trace(trace)
    lists = {"слова": [r["запись"] for r in dom.search_words(query, k=10)]}
    if _vectors_allowed(query):
        with contextlib.redirect_stdout(sys.stderr):
            lists["векторы"] = [r["запись"] for r in dom.search_vectors(query, k=10)]
    score, chans = {}, {}
    for ch, ids in lists.items():
        for rank, d in enumerate(ids, 1):
            score[d] = score.get(d, 0.0) + 1.0 / (RRF_K + rank)
            chans.setdefault(d, []).append(ch)
    top = sorted(score, key=lambda d: (-score[d], dom.order(d)))[:int(k)]
    out = {"trace": tr, "результаты": [{"запись": d, "название": dom.REC[d]["название"],
                                         "rrf": round(score[d], 4), "каналы": chans[d]} for d in top]}
    _log(tr, "search", {"query": query, "k": k}, out["результаты"])
    return out


def t_get_record(record_id, trace=None):
    tr = _trace(trace)
    r = dom.get_record(record_id)
    if "ошибка" in r:
        raise ToolError(r["ошибка"])
    _log(tr, "get_record", {"record_id": record_id}, r)
    return dict({"trace": tr}, **r)


_voc = {}


def _vocab(part="all"):
    """Имена с префиксом rv: в графе: классы, свойства и все локальные имена."""
    if not _voc:
        ns = str(dom.RV)
        q = dom.PREFIXES + "SELECT DISTINCT ?c WHERE { ?x a ?c }"
        _voc["classes"] = sorted({str(r[0])[len(ns):] for r in dom.G.query(q) if str(r[0]).startswith(ns)})
        q = dom.PREFIXES + "SELECT DISTINCT ?p WHERE { ?s ?p ?o }"
        _voc["props"] = sorted({str(r[0])[len(ns):] for r in dom.G.query(q) if str(r[0]).startswith(ns)})
        names = set()
        for t in dom.G:
            for x in t:
                if str(x).startswith(ns):
                    names.add(str(x)[len(ns):])
        _voc["all"] = names
    return _voc[part] if part != "all" else _voc["all"]


def t_sparql_query(query, limit=20, trace=None):
    tr = _trace(trace)
    body = re.sub(r"(?m)#.*$", "", query)
    body = re.sub(r"<[^>]*>", "<>", body)               # слова внутри IRI не считаются
    body = re.sub(r'"[^"]*"', '""', body)               # и внутри строк тоже
    if UPDATE_WORDS.search(body):
        raise ToolError("запрос изменяет граф: разрешены только SELECT и ASK")
    if SERVICE_WORD.search(body):
        raise ToolError("SERVICE запрещён: сервер не обращается к чужим точкам доступа")
    unknown = sorted(set(re.findall(r"\brv:([\w\-]+)", body)) - _vocab())
    if unknown:
        raise ToolError("в графе нет имён " + ", ".join("rv:" + u for u in unknown) + ". Классы: "
                        + ", ".join("rv:" + c for c in _vocab("classes")) + ". Свойства: "
                        + ", ".join("rv:" + c for c in _vocab("props")))
    r = dom.sparql_query(query, limit=min(int(limit), LIMIT_MAX))
    if "ошибка" in r:
        raise ToolError(r["ошибка"] + ". Схема графа — ресурс kurs://graph/schema")
    _log(tr, "sparql_query", {"query": query}, r)
    return dict({"trace": tr}, **r)


def t_ready_articles(trace=None):
    tr = _trace(trace)
    with contextlib.redirect_stdout(sys.stderr):
        r = dom.ready_articles()
    _log(tr, "ready_articles", {}, r)
    return dict({"trace": tr}, **r)


def t_verify_answer(answer, trace):
    tr = _trace(trace)
    with _lock:
        results = list(_traces[tr])
    v = check(answer, results, dom)
    return {"trace": tr, "итог": v["итог"], "ссылки": v.get("ссылки", []), "замечания": v.get("замечания", [])}


IMPL = {"search": t_search, "get_record": t_get_record, "sparql_query": t_sparql_query,
        "ready_articles": t_ready_articles, "verify_answer": t_verify_answer}


def call_tool(name, args):
    """Вызов инструмента по имени: (структурированный результат, признак ошибки выполнения).

    Неизвестное имя — ошибка протокола: вызывающий отвечает кодом -32602 (KeyError).
    Ошибка проверки аргументов или выполнения — результат с isError=true и текстом для модели.
    """
    if name not in IMPL:
        raise KeyError(name)
    try:
        args = validate(name, dict(args or {}))
        return IMPL[name](**args), False
    except ToolError as e:
        return {"ошибка": str(e)}, True
    except Exception as e:                         # сбой реализации тоже идёт модели текстом
        return {"ошибка": f"{type(e).__name__}: {str(e)[:200]}"}, True


def tool_result(structured, is_error):
    """Результат tools/call: текст для модели и структурированные данные по outputSchema."""
    text = json.dumps(structured, ensure_ascii=False)
    res = {"content": [{"type": "text", "text": text}], "isError": is_error}
    if not is_error:
        res["structuredContent"] = structured
    return res


# ---------------------------------------------------------------- ресурсы
def _schema_text():
    q = dom.PREFIXES + ("SELECT ?c (COUNT(?x) AS ?n) WHERE { ?x a ?c . FILTER(STRSTARTS(STR(?c), STR(rv:))) } "
                        "GROUP BY ?c ORDER BY DESC(?n)")
    classes = [(dom.short(r[0]), int(r[1])) for r in dom.G.query(q)]
    q = dom.PREFIXES + ("SELECT ?p (COUNT(*) AS ?n) WHERE { ?s ?p ?o . FILTER(STRSTARTS(STR(?p), STR(rv:))) } "
                        "GROUP BY ?p ORDER BY DESC(?n)")
    props = [(dom.short(r[0]), int(r[1])) for r in dom.G.query(q)]
    lines = ["# Схема графа знаний редактора", "", "Префикс: `PREFIX rv: <http://example.org/review.owl#>`", "",
             "## Классы и число экземпляров", ""]
    lines += [f"- rv:{c} — {n}" for c, n in classes]
    lines += ["", "## Свойства и число троек", ""]
    lines += [f"- rv:{p} — {n}" for p, n in props]
    lines += ["", "## Пример", "", "```sparql",
              "SELECT ?рец ?кто WHERE { ?рец rv:на_статью rv:P3 ; rv:рецензент ?кто }", "```"]
    return "\n".join(lines)


def _index_text():
    rows = sorted(dom.REC.values(), key=lambda r: dom.order(r["id"]))
    return "\n".join(["# Записи положения о статьях", ""] +
                     [f"- {r['id']} ({r['тип']}): {r['название']}" for r in rows])


RESOURCES = [
    {"uri": "kurs://graph/schema", "name": "graph-schema", "title": "Схема графа знаний",
     "description": "классы, свойства и число троек графа журнала рецензий", "mimeType": "text/markdown"},
    {"uri": "kurs://regulation/index", "name": "regulation-index", "title": "Оглавление положения",
     "description": "31 запись положения: номер, тип, название", "mimeType": "text/markdown"},
]
RESOURCE_TEMPLATES = [
    {"uriTemplate": "kurs://record/{id}", "name": "record", "title": "Запись положения",
     "description": "полный текст записи положения по номеру, например kurs://record/R65",
     "mimeType": "application/json"},
]


def read_resource(uri):
    """Содержимое ресурса или KeyError, если ресурса нет (ошибка -32602 в редакции 2026-07-28)."""
    if uri == "kurs://graph/schema":
        return {"uri": uri, "mimeType": "text/markdown", "text": _schema_text()}
    if uri == "kurs://regulation/index":
        return {"uri": uri, "mimeType": "text/markdown", "text": _index_text()}
    m = re.fullmatch(r"kurs://record/([RSTrst]\d{2})", uri or "")
    if m:
        r = dom.get_record(m.group(1))
        if "ошибка" not in r:
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(r, ensure_ascii=False)}
    raise KeyError(uri)


# ---------------------------------------------------------------- шаблоны запросов (prompts)
PROMPTS = [
    {"name": "editor_question", "title": "Вопрос редактора с проверкой",
     "description": "Вопрос по положению и журналу рецензий: порядок вызовов, ссылки, проверка ответа",
     "arguments": [{"name": "question", "description": "вопрос редактора", "required": True}]},
]


def get_prompt(name, arguments):
    if name != "editor_question":
        raise KeyError(name)
    q = (arguments or {}).get("question")
    if not q:
        raise ValueError("нужен аргумент question")
    text = (f"Вопрос редактора: {q}\n\nПорядок работы: найди записи через search, формулировки возьми из get_record, "
            "факты о статьях — из ready_articles или sparql_query; передавай trace из первого результата во все "
            "вызовы. Ставь номера записей и статей в квадратных скобках. Перед ответом вызови verify_answer и "
            "исправь ответ по замечаниям. Если в данных ответа нет, напиши: «В данных ответа нет».")
    return {"description": "вопрос редактора с порядком вызовов",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}]}

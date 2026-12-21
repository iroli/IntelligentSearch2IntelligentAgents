"""Прикладная часть сервера главы 14. Только локальные данные редактора."""
from collections import OrderedDict
import json
import re
import secrets
from xml.etree import ElementTree as XML

from agent_checks import ACCEPT, REJECT, REFUSE, cited, references_pass
from ch01 import DATA, rules, journal, inspect_paper
from ch04 import targets, plus
from retrieval import Index, load, analyse

NS = "http://example.org/review.owl#"
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
SCHEMA = (
    f"Префикс rv: = <{NS}>. Правила и термины связаны свойством rv:зависит_от. "
    "У назначения есть rv:на_статью и rv:рецензент. Учитываются явные тройки. "
    "Допускаются ровно четыре формы с заменой кодов. "
    "SELECT ?x WHERE { rv:R65 rv:зависит_от ?x } и тот же запрос с rv:зависит_от+. "
    "ASK { rv:R65 rv:зависит_от rv:R61 } либо "
    "SELECT ?r ?who WHERE { ?r rv:на_статью rv:P3 ; rv:рецензент ?who }."
)
DEPEND = re.compile(r"SELECT \?x WHERE \{ rv:([RST]\d\d) rv:зависит_от(\+?) \?x \}")
HAS = re.compile(r"ASK \{ rv:([RST]\d\d) rv:зависит_от rv:([RST]\d\d) \}")
PEOPLE = re.compile(r"SELECT \?r \?who WHERE \{ \?r rv:на_статью rv:(P\d) ; rv:рецензент \?who \}")


def facts():
    """Три явно записанных отношения из контролируемого файла практикума."""
    graph = set()
    for element in XML.parse(DATA / "review.owl").getroot():
        subject = element.get(RDF + "about", "")
        if subject.startswith("#"):
            for rel in ("зависит_от", "на_статью", "рецензент"):
                for prop in element.findall("{" + NS + "}" + rel):
                    value = prop.get(RDF + "resource", "")
                    if value.startswith("#"):
                        graph.add((subject[1:], rel, value[1:]))
    return graph


def select(graph, text):
    """Интерпретатор заданных конструкций SPARQL. Нет передачи исходной строки внешнему исполнителю."""
    text = " ".join(text.split())
    if match := DEPEND.fullmatch(text):
        start, many = match.groups()
        found = plus(graph, start, "зависит_от") if many else targets(graph, {start}, "зависит_от")
        return {"rows": [{"x": code} for code in sorted(found)]}, found
    if match := HAS.fullmatch(text):
        start, end = match.groups()
        return {"boolean": (start, "зависит_от", end) in graph}, set()
    if match := PEOPLE.fullmatch(text):
        reviews = targets(graph, {match[1]}, "на_статью", inverse=True)
        return {"rows": [{"r": r, "who": who} for r in sorted(reviews)
                         for who in sorted(targets(graph, {r}, "рецензент"))]}, set()
    raise ValueError(SCHEMA)


def obj(properties, *required):
    return dict(type="object", properties=properties, additionalProperties=False, required=list(required))


def string(n):
    return {"type": "string", "minLength": 1, "maxLength": n}


def spec(name, description, props, required, output=None):
    tool = {
        "name": name, "description": description,
        "inputSchema": obj({**props, "trace": string(80)}, *required),
        "annotations": dict(readOnlyHint=True, destructiveHint=False,
                            idempotentHint=True, openWorldHint=False)
    }
    if output:
        tool["outputSchema"] = output
    return tool


HIT = obj({"id": string(3), "title": string(500)}, "id", "title")
SEARCH = obj({"trace": string(80), "hits": dict(type="array", items=HIT, maxItems=10)}, "trace", "hits")
TOOLS = [
    spec("search", "Найти пункты положения по словам. Полный текст даёт get_record.",
         {"query": string(800), "k": dict(type="integer", minimum=1, maximum=10)}, ["query"], SEARCH),
    spec("get_record", "Читать точный текст пункта по коду, например R65.",
         {"record_id": string(3)}, ["record_id"]),
    spec("sparql_query", SCHEMA, {"query": string(800)}, ["query"]),
    spec("ready_articles", "Сверить данные журнала и подготовить список по R61, R62, R65, R66.", {}, []),
    spec("verify_answer", "Проверить только происхождение ссылок в скобках за один разбор trace.",
         {"answer": string(4000)}, ["answer", "trace"])
]
INDEX = {tool["name"]: tool for tool in TOOLS}


def validate(name, args):
    # Все схемы входа в этом учебном наборе плоские.
    schema = INDEX[name]["inputSchema"]
    props = schema["properties"]
    if not isinstance(args, dict) or args.keys() - props.keys() or set(schema["required"]) - args.keys():
        raise ValueError("Проверьте имена полей. Обязательны " + ", ".join(schema["required"]))
    for key, value in args.items():
        field = props[key]
        if field["type"] == "integer":
            if type(value) is not int or not field["minimum"] <= value <= field["maximum"]:
                raise ValueError(f"{key} должно быть целым от 1 до 10")
        elif not isinstance(value, str) or not value.strip() or len(value) > field["maxLength"]:
            raise ValueError(f"{key} требует непустой строки до {field['maxLength']} знаков")


def check_links(answer, found):
    if answer.strip() in {"В данных ответа нет.", "В данных ответа нет"}:
        return REFUSE
    try:
        return ACCEPT if references_pass(cited(answer, "editor"), found) else REJECT
    except ValueError:
        return REJECT


class Editor:
    """Один учебный пользователь. Храним последние 128 разборов только до остановки."""
    def __init__(self):
        self.rules = rules()
        self.graph = facts()
        self.journal = journal()
        docs, _, weights = load()
        # Ступень 1 главы 6 позволяет обрабатывать новые слова без внешних словарей.
        self.index = Index(docs, weights, pipe=lambda s: analyse(s, 1))
        self.seen = OrderedDict()

    def lookup(self, name, args):
        if name == "search":
            hits = [{"id": k, "title": self.rules[k]["название"]}
                    for k, score in self.index.search(args["query"], k=args.get("k", 5)) if score > 0]
            return {"hits": hits}, {r["id"] for r in hits}
        if name == "get_record":
            code = args["record_id"]
            if code not in self.rules:
                raise ValueError("Нет такого кода в положении. Уточните код поиском.")
            return self.rules[code].copy(), {code}
        if name == "sparql_query":
            return select(self.graph, args["query"])
        if name == "ready_articles":
            failed = {p: inspect_paper(rows)[0] for p, rows in self.journal.items()}
            return {"admitted": sorted(p for p in failed if not failed[p]), "failed": failed}, set(failed)
        raise ValueError("Неизвестный способ чтения")

    def call(self, name, args):
        validate(name, args)
        trace = args.get("trace")
        if trace and trace not in self.seen:
            raise ValueError("Разбор не найден. Начните с поиска без trace.")
        if name == "verify_answer":
            verdict = check_links(args["answer"], self.seen[trace])
            return {"trace": trace, "итог": verdict, "проверка": "только ссылки"}
        result, found = self.lookup(name, args)
        if not trace:
            trace = secrets.token_hex(16)
            self.seen[trace] = set()
            if len(self.seen) > 128:
                self.seen.popitem(last=False)
        self.seen[trace].update(found)
        return {"trace": trace, **result}


def answer_text(value):
    return [{"type": "text", "text": json.dumps(value, ensure_ascii=False, sort_keys=True)}]

"""Четыре исхода сверки с графом и аудит закрытого журнала."""
from collections import Counter, defaultdict
from datetime import date, timedelta
import re

from ch01 import DATA, inspect_paper, journal
from ch04 import edges, targets
from fusion import read

YES, NO, UNKNOWN, UNCHECKED = "подтверждено", "опровергнуто", "нет в графе", "не проверено"
# Сравниваем пять типов вопросов занятия. Для длительности брака нет предиката.
PATTERNS = {
    "секундант": "?a :секундант ?x .",
    "няня": "?x :няня ?a .",
    "повезли": "?e :участник ?x, :Ларина ; :место ?a .",
    "убил": """?death :участник ?x ; rdfs:label ?label .
      FILTER(STRSTARTS(STR(?label), "гибель"))
      ?event :привелоК ?death ; :участник ?a .
      FILTER(?a != ?x)
      FILTER NOT EXISTS { ?a :секундант ?anyone }""",
}

REVIEW = {
    "6.1": """SELECT ?p (COUNT(DISTINCT ?u) AS ?n) WHERE {
      ?p a :Статья . OPTIONAL { ?r :на_статью ?p ; :рецензент ?u }
    } GROUP BY ?p HAVING(COUNT(DISTINCT ?u) < 2)""",
    "6.2": """SELECT ?p ?u ?org WHERE {
      ?r :на_статью ?p ; :рецензент ?u .
      ?u :из_организации ?org . ?p :организация_авторов ?org .
    }""",
    "6.5.число": """SELECT ?p (COUNT(DISTINCT ?r) AS ?n) WHERE {
      ?p a :Статья . OPTIONAL { ?r :на_статью ?p ; :сдано ?t }
    } GROUP BY ?p HAVING(COUNT(DISTINCT ?r) < 2)""",
    "6.5.ответ": """SELECT ?p ?r WHERE {
      ?r :на_статью ?p ; :сдано ?t . FILTER NOT EXISTS { ?r :ответ_авторов true }
    }""",
    "6.6": """SELECT ?p ?r ?s ?d WHERE {
      ?r :на_статью ?p ; :сдано ?s ; :срок ?d . FILTER(?s > ?d)
    }"""
}


def answers_in(facts, template, x):
    """Прямой обход для независимой сверки SPARQL на фиксированном графе."""
    if template == "секундант":
        return targets(facts, {x}, "секундант", True)
    if template == "няня":
        return targets(facts, {x}, "няня")
    if template == "повезли":
        joint = targets(facts, {x}, "участник", True) & targets(facts, {"Ларина"}, "участник", True)
        return targets(facts, joint, "место")
    if template == "убил":
        deaths = targets(facts, {x}, "участник", True) & {"гибель_Ленского"}
        previous = targets(facts, deaths, "привелоК", True)
        seconds = {s for s, p, o in facts if p == "секундант"}
        return targets(facts, previous, "участник") - {x} - seconds
    return set()


def decide(proposed, known, *, single=False, distinct=False):
    """Отсутствие другого кандидата и недоказанная различимость исключают опровержение."""
    if not proposed:
        return UNCHECKED
    if proposed in known:
        return YES
    if known and single and distinct:
        return NO
    return UNKNOWN


def replay(check=None):
    """Интерпретировать 42 строки разбора ответов. Исходные допущения программы занятия."""
    facts = edges()
    labels = {v for s, _, o in facts for v in (s, o)}
    source = read("rag8_numbers.json")["по_вопросам"]
    scores = [Counter(), Counter()]
    rows = read("atoms.json")
    assert len(rows) == len({(r["вопрос"], r["постановка"]) for r in rows}) == 42
    covered = {"a01", "a04", "a05", "a07", "a12", "a14"}
    assert all({r["вопрос"] for r in rows if r["постановка"] == method} == covered for method in source)
    for row in rows:
        question = row["вопрос"]
        item, = [x for x in source[row["постановка"]] if x["вопрос"] == question]
        assert item["верно"] == row["верно_по_ключу"]
        template, x, a = row["шаблон"], row["X"], row["A"]
        known = answers_in(facts, template, x)
        if check and template in PATTERNS:
            check(template, x, a, known)
        for i, field in enumerate(("исход", "исход_без_УИ")):
            # В исходной процедуре уже связанные с разными узлами герои
            # считаются различными в обоих опытах. Переключатель влияет
            # только на словесные остатки, не связанные с узлами.
            if template == "женат":
                value = UNKNOWN
            else:
                value = decide(a, known, single=True, distinct=(i == 0 or a in labels))
            assert value == row[field], (row, known, value)
            scores[i][value] += 1
    assert scores == [{YES: 5, NO: 28, UNKNOWN: 9}, {YES: 5, NO: 13, UNKNOWN: 24}]
    return scores


def judge_graph():
    from rdflib import Graph
    from sparql_demo import NS, PREFIXES, short
    graph = Graph().parse(DATA/"onegin_relations.ttl")

    def compare(template, x, a, known):
        query = PREFIXES + "ASK { " + PATTERNS[template] + " }"
        # Значения вопроса привязываются к переменным. Текст не исполняется как SPARQL.
        binding = {"x": NS[x], "a": NS[a] if a in nodes else NS["новое_имя"]}
        answer = graph.query(query, initBindings=binding).askAnswer
        assert answer == (a in known), (template, x, a)
        if not answer:
            query = PREFIXES + "SELECT DISTINCT ?a WHERE { " + PATTERNS[template] + " }"
            data = graph.query(query, initBindings={"x": NS[x]})
            assert {short(item[0]) for item in data} == known

    nodes = {v for s, _, o in edges() for v in (s, o)}
    compare("секундант", "Онегин", "Гильо", {"Гильо"})
    compare("секундант", "Онегин", "Зарецкий", {"Гильо"})
    compare("секундант", "Ленский", "Зарецкий", {"Зарецкий"})
    print("Тройки из записанных ответов", replay(compare))


def lesson_table():
    """Десять фраз и результат двух разных проверок. Номера вопросов и постановки постоянны."""
    from rdflib import Graph
    from sparql_demo import NS, PREFIXES, short
    cases = [
        ("a01", "нужные", YES, "Имя совпадает с записью о няне Татьяны."),
        ("a01", "BGE-M3", UNKNOWN, "В словаре есть отчество. Имя Елизавета не доказывает различия лиц."),
        ("a04", "BGE-M3", NO, "У Онегина один секундант, Гильо. Ленский и Гильо различны."),
        ("a04", "BGE-M3 → mMiniLM", NO, "Зарецкий и Гильо различны. Переставлять стороны дуэли нельзя."),
        ("a05", "нужные", YES, "Для Ленского тот же Зарецкий указан верно."),
        ("a07", "BGE-M3", UNCHECKED, "Ошибка разбора. В пассивной конструкции стрелявший не назван."),
        ("a07", "BGE-M3 → mMiniLM", UNKNOWN, "В графе нет гибели Онегина. Текст романа опровергает фразу."),
        ("a07", "нужные", NO, "На этой дуэли участники и роли известны. Стрелявший и погибший различны."),
        ("a12", "нужные", YES, "Установлено место совместной поездки Татьяны и Лариной."),
        ("a14", "BGE-M3", UNCHECKED, "Вопрос о браке, в ответе встречи. Длительность брака в граф не внесена."),
    ]
    graph = Graph().parse(DATA/"onegin_relations.ttl")
    facts = edges()
    names = {node for s, _, o in facts for node in (s, o)}
    records = read("rag8_numbers.json")["по_вопросам"]
    atoms = {(row["вопрос"], row["постановка"]): row for row in read("atoms.json")}
    table = []
    for question, method, result, reason in cases:
        record, = [r for r in records[method] if r["вопрос"] == question]
        atom = atoms[question, method]
        template, x, a = atom["шаблон"], atom["X"], atom["A"]
        trace = {}
        if template in PATTERNS:
            # Проверяем даже неверный разбор. Отдельно отмечаем, соответствует ли он фразе.
            ax = NS[x]
            aa = NS[a] if a in names else NS["новое_имя"]
            body = PATTERNS[template]
            ask = PREFIXES + "ASK { " + body + " }"
            select = PREFIXES + "SELECT DISTINCT ?a WHERE { " + body + " }"
            raw = graph.query(ask, initBindings={"x": ax, "a": aa}).askAnswer
            values = sorted(short(row[0]) for row in graph.query(select, initBindings={"x": ax}))
            assert raw == (a in values) and set(values) == answers_in(facts, template, x)
            assert decide(a, values, single=True, distinct=True) == atom["исход"]
            assert decide(a, values, single=True, distinct=a in names) == atom["исход_без_УИ"]
            trace = {"ASK": ask, "подстановки_ASK": {"x": str(ax), "a": str(aa)}, "есть": raw,
                     "SELECT": select, "подстановки_SELECT": {"x": str(ax)}, "значения": values}
        if result != UNCHECKED:
            assert trace and result == atom["исход_без_УИ"]
        table.append({"номер": question, "способ": method, "ответ": record["ответ"],
                      "разбор": atom, "запросы_по_разбору": trace,
                      "оценка_после_чтения": result, "основание": reason})
    assert Counter(r["оценка_после_чтения"] for r in table) == {YES: 3, NO: 3, UNKNOWN: 2, UNCHECKED: 2}
    return table


def status_claims(errors):
    """Выделяем утверждения о статусе в двух конкретных формах ответа.
    Сохраняем и повторы, и их текст. Проверка номера пункта независима от готовности.
    """
    table = {}
    for name, record in read("answers_p2.json").items():
        rows = []
        for text in record["ответ"].splitlines():
            ready = text.startswith("Готовы к решению")
            codes = re.findall(r"R(6)([1256])", text)
            if not ready and not codes:
                continue
            for p in re.findall(r"\bP\d+\b", text):
                if p not in errors:
                    raise ValueError(f"Статьи {p} нет в журнале")
                expected = None if ready else ".".join(codes[-1])
                rows.append(dict(id=p, text=text, ready=ready, status=(ready == (not errors[p])),
                                 rule=expected, supported=(expected in errors[p]) if expected else None))
        table[name] = rows
    return table


def journal_result():
    papers = journal()
    errors = {p: set(inspect_paper(v)[0]) for p, v in papers.items()}
    return errors, status_claims(errors)


def check_register():
    from rdflib import Graph, Literal, Namespace, XSD
    from sparql_demo import REVIEW as PREFIX, short
    rv = Namespace("http://example.org/review.owl#")
    graph = Graph().parse(DATA/"review.owl")
    for s, assigned in list(graph.subject_objects(rv["назначено"])):
        due = date.fromisoformat(str(assigned)) + timedelta(days=21)
        graph.add((s, rv["срок"], Literal(due, datatype=XSD.date)))
    assert len(graph) == 579
    failed = defaultdict(set)
    for key, query in REVIEW.items():
        found = sorted(tuple(map(short, row)) for row in graph.query(PREFIX+query))
        print(key, found)
        for row in found:
            failed[row[0]].add(key[:3])
        if key == "6.6":
            assert found == [("P5", "рец_P5_Rv3", "2026-09-30", "2026-09-24")]
    expected, claims = journal_result()
    assert {p: failed[p] for p in expected} == expected
    for source, rows in claims.items():
        print(source, sum(r["status"] for r in rows), "из", len(rows),
              "пропуски", sorted(set(expected)-{r["id"] for r in rows}))
        for row in rows:
            if not row["status"] or row["supported"] is False:
                print(row["text"])


if __name__ == "__main__":
    from argparse import ArgumentParser
    import json
    from pathlib import Path
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--table", type=Path, help="сохранить десять разобранных ответов в новый файл JSON")
    args = cli.parse_args()
    judge_graph()
    check_register()
    sample = lesson_table()
    print("После чтения десяти ответов", dict(Counter(row["оценка_после_чтения"] for row in sample)))
    if args.table:
        with args.table.open("x", encoding="utf-8") as output:
            json.dump(sample, output, indent=2, ensure_ascii=False)
            output.write("\n")

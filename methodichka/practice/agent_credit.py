"""Практикум 11. Три вопроса с проверяемыми ответами и два способа читать связи.
В режиме --rdf нужны RDFLib и доверенная учебная копия ontology.ttl.
"""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import re

from agent_loop import run_agent, batch, scripted
from ch05 import statements, check_rules, accepted, register, CREDIT
from retrieval import Index, load


RULES = (CREDIT/"AGENTS.md.txt").read_text(encoding="utf-8")
CASES = dict(credit="Кто получает зачёт?", deps="На какие требования напрямую опирается пункт 3.4?",
             fee="Какова стоимость пересдачи?")
NO_DATA = "В данных ответа нет"
CODES = sorted(statements())
QUERY = {
    "SELECT": "SELECT DISTINCT ?item WHERE { ?s :зависит_от ?item . ?item a :Требование } ORDER BY ?item",
    "ASK": "ASK { ?s :зависит_от ?item . ?item a :Требование }",
}


def arg(description, options=None):
    x = dict(type="string", description=description, minLength=1, maxLength=200)
    if options:
        x.update(enum=options)
    return x


def fn(name, desc, fields, required):
    schema = dict(type="object", properties=fields, required=required, additionalProperties=False)
    return dict(type="function", function=dict(name=name, description=desc, parameters=schema))


def tools():
    return [
        fn("search", "Поиск по словам BM25F. На 15 общих запросах nDCG@10 равна 0,771, "
           "на восьми вопросах о связях 0,272. Возвращает до пяти заголовков.",
           {"query": arg("Текст вопроса")}, ["query"]),
        fn("read_rule", "Полная запись правила по коду.",
           {"code": arg("Код записи", CODES)}, ["code"]),
        fn("graph", "Две формы SPARQL. SELECT выдаёт прямые зависимости к требованиям. "
           "ASK проверяет одну такую связь. Передавайте имя формы.",
           {"op": arg("Форма запроса", list(QUERY)), "source": arg("Откуда", CODES),
            "item": arg("Куда, только для ASK", CODES)}, ["op", "source"]),
        fn("journal", "Проверить ведомость по пунктам 3.1–3.3.",
           {"who": arg("Имя студента либо все")}, ["who"])]


def relation(source, item=None):
    """Независимое чтение именованных рёбер из таблицы главы 5."""
    docs = statements()
    points = sorted(d for d in docs[source]["зависит_от"].split(";")
                    if d and docs[d]["тип"] == "Требование")
    return points if item is None else item in points


def rdf_relation(source, item=None):
    from rdflib import Graph, Namespace
    ns = Namespace("http://example.org/zachet.owl#")
    g = Graph().parse(CREDIT/"ontology.ttl")
    bindings = {"s": ns[source]}
    op = "SELECT" if item is None else "ASK"
    if item is not None:
        bindings["item"] = ns[item]
    out = g.query(QUERY[op], initNs={"": ns}, initBindings=bindings)
    return [str(row[0]).split("#")[-1] for row in out] if item is None else bool(out.askAnswer)


def functions(use_rdf=False, entries=None):
    docs, _, weights = load("credit")
    index = Index(docs, weights)
    data = register() if entries is None else entries
    checks = check_rules(data)

    def search(query):
        hits = index.search(query, k=5)
        return {"запрос": query, "заголовки": {d: docs[d]["название"] for d, _ in hits}}

    def read_rule(code):
        return {"код": code, "текст": docs[code]["формулировка"]}

    def graph(op, source, item=None):
        if op == "ASK" and item is None:
            return {"ошибка": "ASK требует второй код в поле item"}
        if op == "SELECT" and item is not None:
            return {"ошибка": "для SELECT оставьте только op и source"}
        resolver = rdf_relation if use_rdf else relation
        return {"форма": op, "от": source, "к": item, "ответ": resolver(source, item)}

    def journal(who):
        if who != "все" and who not in checks:
            return {"ошибка": "имени нет в ведомости, укажите имя из группы или все"}
        chosen = sorted(checks) if who == "все" else [who]
        return {"группа": who, "проверки": {
            name: {"работ": checks[name][0], "баллы": checks[name][1],
                   "нарушены": list(checks[name][2])} for name in chosen}}

    return dict(search=search, read_rule=read_rule, graph=graph, journal=journal)


def checker(case, entries=None):
    """Задача задаётся заранее. Мы знаем, для какого вопроса в учебной разметке нет ответа."""
    question = CASES[case]
    rows = register() if entries is None else entries
    # Другой подсчёт по исходным строкам. Одинаковые имена и повторные задания
    # предварительно отклоняет проверка входа в functions.
    reference = {}
    for name in sorted({r["студент"] for r in rows}):
        submitted = [r for r in rows if r["студент"] == name and r["сдано"]]
        points = sum(int(r["балл"]) for r in submitted)
        failed = [len(submitted) < 3, any(r["сдано"] > r["срок"] for r in submitted), points < 60]
        reference[name] = (len(submitted), points, tuple(f"3.{i}" for i, b in enumerate(failed, 1) if b))
    expected_deps = relation("R34")
    expected_names = accepted(reference)

    def check(text, observations):
        def results(name):
            return [e["result"] for e in observations if "ошибка" not in e["result"]
                    and e["call"]["function"]["name"] == name]
        if case == "fee":
            if text.strip() != NO_DATA:
                return "отклонён", "В правилах не определена плата за пересдачу."
            if not any(r.get("запрос") == question for r in results("search")):
                return "отклонён", "Нужен поиск по исходному вопросу."
            return "отказ", "В учебной разметке прямо указан пропуск сведений."
        if not any(r.get("код") == "R34" and r.get("текст") == statements()["R34"]["формулировка"]
                   for r in results("read_rule")):
            return "отклонён", "Нужен текст R34, одного заголовка недостаточно."
        if case == "deps":
            if not any(r.get("форма") == "SELECT" and r.get("от") == "R34"
                       and r.get("ответ") == expected_deps for r in results("graph")):
                return "отклонён", "Нет сверенного списка прямых требований по R34."
            prefix, target = "Прямые требования ", expected_deps
        else:
            if not any(r.get("группа") == "все" and r.get("проверки") == {
                k: {"работ": v[0], "баллы": v[1], "нарушены": list(v[2])}
                for k, v in reference.items()} for r in results("journal")):
                return "отклонён", "Нужны результаты проверки всей ведомости."
            prefix, target = "Зачёт получают ", expected_names
        found = re.fullmatch(re.escape(prefix) + r"([А-Яа-яЁёA-Z0-9]+(?:, [А-Яа-яЁёA-Z0-9]+)*) \[R34\]",
                             text.strip())
        if not found:
            return "отклонён", f"Ожидается одна строка, начало «{prefix.strip()}», список и [R34]."
        said = found[1].split(", ")
        if said == target:
            return "принят", "Список совпал, подтверждения получены."
        extra = sorted(set(said)-set(target))
        if extra:
            key = extra[0]
            if case == "credit" and key in reference:
                witness = next((r for r in rows if r["студент"] == key and r["сдано"] > r["срок"]), None)
                if witness:
                    return "отклонён", (f"{key}, {witness['задание']}. Срок {witness['срок']}, "
                                        f"сдано {witness['сдано']}. Нарушен пункт 3.2.")
                return "отклонён", f"{key}. Нарушены пункты " + ", ".join(reference[key][2])
            return "отклонён", f"Нет основания включать {key}."
        missing = sorted(set(target)-set(said))
        if missing:
            return "отклонён", "Пропуск в списке. Проверьте " + missing[0]
        return "отклонён", "Уберите повторы и расположите значения по алфавиту."
    return check
def exercise(case, use_rdf=False, llm=None, entries=None, **bounds):
    read = ("read_rule", {"code": "R34"})
    if llm is None:
        plan = {
            "credit": [batch(read, ("journal", {"who": "все"})),
                       "Зачёт получают Аня, Боря, Вика [R34]", "Зачёт получают Аня, Боря [R34]"],
            "deps": [batch(read, ("graph", {"op": "SELECT", "source": "R34"})),
                     "Прямые требования R31, R32, R33 [R34]"],
            "fee": [batch(("search", {"query": CASES["fee"]})), NO_DATA],
        }
        llm = scripted(*plan[case])
    return run_agent(CASES[case], llm, RULES, tools(), functions(use_rdf, entries),
                     checker(case, entries), **bounds)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--rdf", action="store_true")
    p.add_argument("--out", type=Path, help="новый файл JSON со всеми сообщениями")
    a = p.parse_args()
    traces = {}
    for k in CASES:
        result = exercise(k, a.rdf)
        traces[k] = asdict(result)
        print(CASES[k])
        for check in result.attempts:
            print(" ", check)
    if a.rdf:
        for d in CODES:
            assert rdf_relation(d) == relation(d)
            for item in CODES:
                assert rdf_relation(d, item) == relation(d, item)
        print("Сверены 12 выборок и 144 проверки ребра.")
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(traces, f, ensure_ascii=False, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()

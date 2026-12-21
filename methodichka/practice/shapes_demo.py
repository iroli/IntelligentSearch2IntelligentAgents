"""Отчёт pySHACL, ложный путь, проверка шкалы и независимость предупреждений."""
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from pyshacl import validate
from rdflib import Graph, Literal, Namespace, RDF, XSD
from rdflib.namespace import SH

DATA = Path(__file__).resolve().parent / "data"
R = Namespace("http://example.org/review.owl#")


def source():
    graph = Graph().parse(DATA / "review.owl", format="xml")
    assert len(graph) == 565
    for subject, value in list(graph.subject_objects(R.назначено)):
        due = date.fromisoformat(str(value)) + timedelta(days=21)
        graph.add((subject, R.срок, Literal(due, datatype=XSD.date)))
    return graph


def report(g, shapes, accept=False):
    ok, results, message = validate(g, shacl_graph=shapes, inference="none",
                                    allow_warnings=accept)
    rows = []
    for result in results.subjects(RDF.type, SH.ValidationResult):
        node = results.value(result, SH.focusNode)
        level = results.value(result, SH.resultSeverity)
        rows.append((str(node).split("#")[-1], str(level).split("#")[-1],
                     str(results.value(result, SH.resultMessage))))
    return ok, sorted(rows), message


def demonstrate():
    graph = source()
    shapes = Graph().parse(DATA / "shapes.ttl", format="turtle")
    assert (len(graph), len(shapes)) == (579, 45)
    assert len(list(graph.subject_objects(R.на_статью))) == 14
    assert not list(graph.subject_objects(R.имеет_рецензию))
    ok, rows, _ = report(graph, shapes)
    assert not ok
    assert Counter(r[1] for r in rows) == {"Violation": 4, "Warning": 3}
    for row in rows:
        print(*row)
    # Отключаем ограничения с уровнем Violation, сохраняя формы неизменными
    # в основном графе. Остаются только предупреждения в отдельном опыте.
    warnings = Graph().parse(data="""
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix : <http://example.org/review.owl#> .
        :Check a sh:NodeShape ; sh:targetClass :Рецензия ;
          sh:property [ sh:path :ответ_авторов ; sh:hasValue true ;
                        sh:severity sh:Warning ] .
    """, format="turtle")
    assert report(graph, warnings)[0] is False
    ok, only, _ = report(graph, warnings, accept=True)
    assert ok and len(only) == 3
    print("Только предупреждения — False, с allow_warnings=True — True.")

    wrong = shapes + Graph()
    inverse = next(wrong.subjects(SH.inversePath, R.на_статью))
    prop = next(wrong.subjects(SH.path, inverse))
    wrong.set((prop, SH.path, R.имеет_рецензию))
    misplaced = report(graph, wrong)[1]
    assert sum(msg.startswith("6.1") for _, _, msg in misplaced) == 8
    print("С прямым путём сообщения о числе рецензий получают все восемь статей.")

    error = graph + Graph()
    error.add((R.рец_P9_ошибка, RDF.type, R.Рецензия))
    error.add((R.рец_P9_ошибка, R.на_статью, R.P8))
    error.add((R.рец_P9_ошибка, R.рецензент, R.ФИЦ_ИУ))
    delta = set(report(error, shapes)[1]) - set(rows)
    assert {x[1] for x in delta} == {"Violation", "Warning"} and len(delta) == 2
    print("Добавленная запись дала", sorted(delta))

    # Два разных требования по тексту положения.
    distinct = Graph().parse(DATA / "appointments.ttl", format="turtle")

    def failed(paper, data):
        return sorted(msg[:3] for name, _, msg in report(data, distinct)[1] if name == paper)

    assert failed("P4", graph) == ["6.1", "6.5"]
    assigned = graph + Graph()
    assigned.add((R.test, R.на_статью, R.P4))
    assigned.add((R.test, R.рецензент, R.Rv5))
    assert failed("P4", assigned) == ["6.1", "6.5"]  # тот же человек
    assigned.set((R.test, R.рецензент, R.Rv7))
    assert failed("P4", assigned) == ["6.5"]
    assigned.add((R.test, R.сдано, Literal(date(2026, 9, 16))))
    assert failed("P4", assigned) == []
    print("P4 — повтор Rv5 не заменил второго рецензента, сдача Rv7 выполнила второе условие.")

    # Чистая копия P1, затем подмена шкалы. Результаты печатает валидатор.
    clean = Graph()
    keep = {R.P1, R.рец_P1_Rv1, R.рец_P1_Rv2, R.Rv1, R.Rv2}
    for row in graph:
        if row[0] in keep:
            clean.add(row)
    ok, none, message = report(clean, shapes)
    assert ok and not none
    print(message)
    copy = clean + Graph()
    copy.set((R.рец_P1_Rv1, R.шкала, Literal(7)))
    ok, bad, message = report(copy, shapes)
    assert not ok and len(bad) == 1 and "шкала" in bad[0][2]
    print(message)
    assert report(clean, shapes)[0]
    print("Исходная P1 прошла повторную проверку.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Запустите без -O")
    demonstrate()

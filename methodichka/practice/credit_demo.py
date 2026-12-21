"""Пять запросов к правилам зачёта и отчёты по одним формам."""
from datetime import date
from rdflib import Graph, Literal, Namespace, RDF
from rdflib.namespace import SH
from pyshacl import validate

from ch01 import layers
from ch05 import CREDIT, dependencies, register, statements, check_rules, accepted

Z = Namespace("http://example.org/zachet.owl#")
PREFIX = "PREFIX : <http://example.org/zachet.owl#>\n"
QUERIES = (
    """SELECT ?фраза ?источник WHERE {
         :R31 :текст ?фраза . :R31 :источник ?источник
       }""",
    """SELECT DISTINCT ?x WHERE { :R34 :зависит_от+ ?x } ORDER BY ?x""",
    """SELECT DISTINCT ?r WHERE {
         ?r a :Требование . ?r :зависит_от+ :T3
       } ORDER BY ?r""",
    """SELECT ?имя (COUNT(?s) AS ?n) (SUM(?p) AS ?sum) WHERE {
         ?s a :Сдача . ?s :автор ?имя . ?s :балл ?p .
         ?s :сдано ?d . ?s :срок ?t .
       } GROUP BY ?имя
       HAVING (COUNT(?s) >= 3 && SUM(?p) >= 60 &&
               SUM(IF(?d > ?t, 1, 0)) = 0) ORDER BY ?имя""",
    """SELECT DISTINCT ?x WHERE {
         :R33 :зависит_от+ ?x . ?x a :Термин
       } ORDER BY ?x""",
)


def augment(core, data):
    """Копия. Для полного опыта берём только проверенную ведомость."""
    check_rules(data)
    graph = core + Graph()
    # Перечитываем ведомость целиком. В копии не должны остаться старые баллы и даты.
    for sub in set(graph.subjects(RDF.type, Z.Сдача)):
        graph.remove((sub, None, None))
    for k, r in statements().items():
        graph.add((Z[k], Z.текст, Literal(r["формулировка"], lang="ru")))
        graph.add((Z[k], Z.источник, Literal(r["источник"], lang="ru")))
    for row in data:
        if row["сдано"]:
            add_submission(graph, row)
    return graph


def add_submission(graph, row):
    student = Z[row["студент"]]
    sub = Z["сдача_" + row["студент"] + "_" + row["задание"]]
    graph.add((student, RDF.type, Z.Студент))
    graph.add((sub, RDF.type, Z.Сдача))
    graph.add((sub, Z.автор, student))
    graph.add((sub, Z.балл, Literal(int(row["балл"]))))
    for key in ["сдано", "срок"]:
        graph.add((sub, Z[key], Literal(date.fromisoformat(row[key]))))
    return sub


def report(graph, shapes):
    ok, results, _ = validate(graph, shacl_graph=shapes, inference="none")
    violations = [(results.value(node, SH.focusNode), results.value(node, SH.sourceConstraintComponent))
                  for node in results.subjects(RDF.type, SH.ValidationResult)]
    assert bool(ok) == (len(violations) == 0)
    print("Conforms:", ok, [(str(k).split("#")[-1], str(c).split("#")[-1]) for k, c in violations])
    return violations


def run():
    original = Graph().parse(CREDIT / "ontology.ttl")
    shapes = Graph().parse(CREDIT / "shapes.ttl")
    assert len(original) == 150 and len(shapes) == 24
    assert len(set(original.subjects(RDF.type, Z.Сдача))) == 3
    full = augment(original, register())
    assert len(set(full.subjects(RDF.type, Z.Сдача))) == 16
    assert not report(original, shapes)
    # Изменим уже представленную в исходном графе работу. Сумма должна уменьшиться на один.
    updated = [dict(r, балл="21") if r["студент"] == "Аня" and r["задание"] == "зад1"
               else r for r in register()]
    revised = augment(original, updated)
    assert set(revised.objects(Z.сдача_Аня_зад1, Z.балл)) == {Literal(21)}
    assert set(original.objects(Z.сдача_Аня_зад1, Z.балл)) == {Literal(22)}
    assert int(next(iter(revised.query(PREFIX + QUERIES[3])))[2]) == 80
    late = next(r for r in register() if r["студент"] == "Вика" and r["задание"] == "зад2")
    test = original + Graph()
    sub = add_submission(test, dict(late, балл="30"))
    problems = report(test, shapes)
    assert len(problems) == 2
    assert set(problems) == {(sub, SH.MaxInclusiveConstraintComponent),
                              (sub, SH.LessThanOrEqualsConstraintComponent)}
    assert report(full, shapes) == [(sub, SH.LessThanOrEqualsConstraintComponent)]
    incomplete = test + Graph()
    incomplete.remove((sub, Z.балл, None))
    incomplete.remove((sub, Z.срок, None))
    # Отсутствие sh:minCount у двух полей оставляет пропуск без сообщения.
    assert not report(incomplete, shapes)
    complete_shapes = shapes + Graph().parse(CREDIT / "required.ttl")
    assert report(incomplete, complete_shapes) == [(sub, SH.MinCountConstraintComponent)] * 2
    assert report(full, complete_shapes) == [(sub, SH.LessThanOrEqualsConstraintComponent)]
    assert not report(original, complete_shapes)
    fixed = augment(original, [dict(r, сдано=r["срок"]) if r == late else r for r in register()])
    assert not report(fixed, complete_shapes)
    assert [str(row[0]).split("#")[-1] for row in fixed.query(PREFIX + QUERIES[3])] == [
        "Аня", "Боря", "Вика"]
    assert not list(original.query(PREFIX + QUERIES[0]))
    answers = []
    for i, query in enumerate(QUERIES, 1):
        records = list(full.query(PREFIX + query))
        compact = [[str(x).rsplit("#", 1)[-1] for x in row] for row in records]
        print(i, PREFIX + query, compact, sep="\n")
        answers.append(compact)
    r31 = statements()["R31"]
    assert answers[0] == [[r31["формулировка"], r31["источник"]]]
    assert {row[0] for row in answers[1]} == set().union(*layers(dependencies(), "R34"))
    assert answers[2] == [["R32"], ["R34"]]
    assert [row[0] for row in answers[3]] == accepted(check_rules(register()))
    assert answers[3] == [["Аня", "4", "81"], ["Боря", "3", "63"]]
    assert answers[4] == [["T1"], ["T2"], ["T4"]]


if __name__ == "__main__":
    run()

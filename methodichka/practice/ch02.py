"""Логический вывод, булевы матрицы, ограничения и противоречия."""
from itertools import product
from ch01 import journal, links, layers


def compose(left, right):
    return {(x, z) for x, y in left for y2, z in right if y == y2}


def closure(pairs):
    known = set(pairs)
    counts = []
    while True:
        delta = compose(known, known) - known
        counts.append(len(delta))
        if not delta:
            return known, counts
        known |= delta


def matrix(pairs, row, col):
    return [[int((r, c) in pairs) for c in col] for r in row]


def mul(left, right):
    assert len(left[0]) == len(right)
    return [[int(any(x and y for x, y in zip(row, col))) for col in zip(*right)]
            for row in left]


def combine(left, right, op):
    return [[op(x, y) for x, y in zip(a, b)] for a, b in zip(left, right)]


def conflict(types, disjoint):
    return combine(mul(types, disjoint), types, min)


def run():
    J = journal()
    assigned = {p: {r["рецензент"] for r in records} for p, records in J.items()}
    assert all(assigned.values())
    assert not set.intersection(*assigned.values())
    def implies(p, q):
        return not p or q

    for a, b in product([False, True], repeat=2):
        assert (not (a and b)) == (not a or not b)
        assert implies(a, b) == implies(not b, not a)

    graph = links()
    direct = {(x, y) for x, ys in graph.items() for y in ys}
    all_edges, deltas = closure(direct)
    assert deltas == [66, 19, 0]
    for x in graph:
        assert {y for a, y in all_edges if a == x} == {y for l in layers(graph, x) for y in l}
    counts = {x: sum(1 for a, _ in all_edges if a == x) for x in graph}
    assert (counts["R65"], counts["R62"], counts["R91"]) == (14, 7, 15)
    assert sorted(x for x in graph if not counts[x]) == ["S01", "S02"]
    path = ["R65", "R64", "R63", "T07"]
    assert closure(zip(path, path[1:]))[1] == [2, 1, 0]

    # Обе цепочки ведут к организации. Совпадение значений даёт нарушение.
    employees = {(r["рецензент"], r["рецензент_организация"])
                 for rr in J.values() for r in rr}
    reviewers = {(s, r["рецензент"]) for s, rr in J.items() for r in rr}
    authors = {(s, r["авторы_организация"]) for s, rr in J.items() for r in rr}
    bad = compose(reviewers, employees) & authors
    assert bad == {("P3", "ФИЦ ИУ")}
    new_types = {p for _, p in reviewers}
    deltas[0] += len(new_types) + len({s for s, _ in bad})
    assert deltas == [73, 19, 0]
    print("Зависимости R65, R62, R91 —", *(counts[x] for x in ("R65", "R62", "R91")))
    print("Три правила, новые факты по шагам", deltas, "нарушение", sorted(bad))

    labels = ["Требование", "Положение", "Объект"]
    s = matrix(set(zip(labels, labels[1:])), labels, labels)
    plus = combine(s, mul(s, s), max)
    assert plus == [[0, 1, 1], [0, 0, 1], [0, 0, 0]]
    m = [[1, 0, 0]]
    assert combine(m, mul(m, plus), max) == [[1, 1, 1]]
    d = [[0, 1], [1, 0]]
    assert conflict([[1, 0], [0, 1]], d) == [[0, 0], [0, 0]]
    assert conflict([[1, 0], [1, 1]], d) == [[0, 0], [1, 1]]
    assert conflict([[1, 1]], [[0, 0], [0, 0]]) == [[0, 0]]
    assert closure({(0, 2), (1, 2), (2, 3)})[0] - {(0, 2), (1, 2), (2, 3)} == {(0, 3), (1, 3)}
    print("Матрица достижимости для трёх классов", plus)
    print("Строка ФИЦ ИУ меняется с 0 0 на 1 1 в матрице конфликтов.")

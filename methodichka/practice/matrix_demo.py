"""Три правила главы 2. Булевы матрицы строятся заново из таблиц, до чтения OWL."""
import numpy as np
from ch01 import layers, links, rules, rows


def relation(domain, codomain, pairs):
    row = {x: n for n, x in enumerate(domain)}
    column = {y: n for n, y in enumerate(codomain)}
    matrix = np.zeros((len(row), len(column)), dtype=bool)
    for x, y in pairs:
        matrix[row[x], column[y]] = True
    return matrix


def close(matrix):
    """Положительное замыкание. Новые пары учитываются только на следующем шаге."""
    current = matrix.copy()
    added = []
    while True:
        extra = (current @ current) & ~current
        added.append(int(extra.sum()))
        if not extra.any():
            return current, added
        current |= extra


def selected(names, mask):
    return {names[i] for i in np.flatnonzero(mask)}


def run():
    graph = links()
    labels = sorted(graph)
    direct = relation(labels, labels, ((x, y) for x in labels for y in graph[x]))
    reachable, deltas = close(direct)
    assert deltas == [66, 19, 0]
    for i, x in enumerate(labels):
        assert selected(labels, reachable[i]) == {y for level in layers(graph, x) for y in level}
    print("Только зависимости", deltas)

    reviews = rows("reviews.csv")
    papers = sorted({r["статья"] for r in reviews})
    people = sorted({r["рецензент"] for r in reviews})
    orgs = sorted({r[key] for r in reviews for key in ("рецензент_организация", "авторы_организация")})
    ids = range(len(reviews))
    # Каждая строка таблицы обозначает одну запись о рецензии.
    papers_by_review = relation(ids, papers, enumerate(r["статья"] for r in reviews))
    people_by_review = relation(ids, people, enumerate(r["рецензент"] for r in reviews))
    employer = relation(people, orgs, ((r["рецензент"], r["рецензент_организация"]) for r in reviews))
    authors = relation(papers, orgs, ((r["статья"], r["авторы_организация"]) for r in reviews))
    have_type = people_by_review.any(axis=0)
    common = (papers_by_review.T @ people_by_review @ employer) & authors
    violations = common.any(axis=1)
    assert int(have_type.sum()) == 6
    assert selected(papers, violations) == {"P3"}
    assert selected(orgs, common[papers.index("P3")]) == {"ФИЦ ИУ"}
    # Все шесть типов следуют на первом шаге из таблиц. В review.owl они уже записаны.
    all_counts = deltas.copy()
    all_counts[0] += int(have_type.sum() + violations.sum())
    assert all_counts == [73, 19, 0]
    print("По таблицам с учётом типов и нарушения", all_counts)

    classes = ["Требование", "Термин", "Раздел", "Положение", "Рецензент", "Организация", "Объект"]
    hierarchy = [(x, "Положение") for x in classes[:3]] + [(x, "Объект") for x in classes[3:6]]
    plus, _ = close(relation(classes, classes, hierarchy))
    opposed = [("Рецензент", "Организация"), ("Рецензент", "Положение"),
               ("Организация", "Положение"), ("Требование", "Термин"),
               ("Требование", "Раздел"), ("Термин", "Раздел")]
    d = relation(classes, classes, opposed)
    d = d | d.T
    names = labels + people + orgs
    facts = [(x, r["тип"]) for x, r in rules().items()]
    facts += [(x, "Рецензент") for x in selected(people, have_type)]
    facts += [(x, "Организация") for x in orgs]
    m = relation(names, classes, facts)
    m1 = m | (m @ plus)
    assert selected(classes, m1[names.index("R65")]) == {"Требование", "Положение", "Объект"}
    assert not ((m1 @ d) & m1).any()
    wrong = m.copy()
    # Область значений при ошибочной ссылке на организацию добавляет ей тип «Рецензент».
    wrong[names.index("ФИЦ ИУ"), classes.index("Рецензент")] = True
    inferred = wrong | (wrong @ plus)
    conflict = (inferred @ d) & inferred
    assert selected(names, conflict.any(axis=1)) == {"ФИЦ ИУ"}
    assert selected(classes, conflict[names.index("ФИЦ ИУ")]) == {"Рецензент", "Организация"}
    print("Временная ошибка", sorted(selected(names, conflict.any(axis=1))))

    theorem = ["Лемма", "Теорема", "Утверждение", "Объект"]
    s = relation(theorem, theorem, [(theorem[i], theorem[2]) for i in (0, 1)] + [(theorem[2], theorem[3])])
    closure, _ = close(s)
    assert selected(theorem, closure[0]) == {"Утверждение", "Объект"}
    for name, v in (("S", s), ("S²", s @ s), ("S⁺", closure), ("S*", closure | np.eye(4, dtype=bool))):
        print(name, v.astype(int), sep="\n")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Запустите без -O")
    run()

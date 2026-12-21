"""Положение, назначения, сданные рецензии и контрпример к C3."""
from collections import Counter, defaultdict
import csv
from datetime import date
from fractions import Fraction
import math
from pathlib import Path
import re

DATA = Path(__file__).resolve().parent / "data"
QUESTION = "на какие положения опирается требование 6.5 о принятии решения редколлегией"


def rows(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def rules():
    return {r["id"]: r for r in rows("corpus_Aprime_standards.csv")}


def links():
    return {k: tuple(filter(None, r["зависит_от"].split(";"))) for k, r in rules().items()}


def layers(graph, start):
    """Обход в ширину. Слой d содержит вершины на кратчайшем расстоянии d+1."""
    seen, frontier = {start}, {start}
    while frontier:
        frontier = {y for x in frontier for y in graph[x]} - seen
        if frontier:
            yield sorted(frontier)
        seen.update(frontier)


def days(row):
    if not row["сдано"]:
        return None
    n = (date.fromisoformat(row["сдано"]) - date.fromisoformat(row["назначено"])).days
    if n < 0:
        raise ValueError("сдача раньше назначения")
    return n


def grade(row):
    top = int(row["шкала"])
    value = int(row["оценка"])
    if not 0 <= value <= top or top <= 0:
        raise ValueError("проверьте оценку и шкалу")
    return Fraction(10 * value, top)


def inspect_paper(records):
    """Один рецензент даёт одну рецензию на статью. Полные повторы убираем."""
    by_owner = {}
    for r in records:
        owner = r["рецензент"]
        if not owner or by_owner.setdefault(owner, r) != r:
            raise ValueError("неоднозначная запись рецензента")
    assigned = list(by_owner.values())
    delivered = [r for r in assigned if days(r) is not None]
    conditions = {
        "6.1": len(assigned) >= 2,
        "6.2": all(r["авторы_организация"] != r["рецензент_организация"] for r in assigned),
        "6.5": len(delivered) >= 2 and all(r["ответ_авторов"] == "да" for r in delivered),
        "6.6": all(days(r) <= 21 for r in delivered),
    }
    mean = sum(map(grade, delivered)) / len(delivered) if delivered else None
    return [k for k, v in conditions.items() if not v], mean


def journal():
    result = defaultdict(list)
    for r in rows("reviews.csv"):
        result[r["статья"]].append(r)
    return dict(result)


def words(text, numbers=False):
    rule = r"\d+\.\d+|[а-яёa-z0-9]+" if numbers else r"[а-яёa-z0-9]+"
    return re.findall(rule, text.lower())


def bm25(texts, query, k1=1.5, b=0.75, tokenizer=words):
    """Формула из главы 6. При равенстве сохраняется порядок ввода."""
    if not texts:
        return []
    counts = {k: Counter(tokenizer(text)) for k, text in texts.items()}
    df = Counter(w for counter in counts.values() for w in counter)
    lens = {k: sum(v.values()) for k, v in counts.items()}
    n = len(counts)
    mean = sum(lens.values()) / n
    if not mean:
        return []
    scores = {}
    for k, freq in counts.items():
        c = k1 * (1 - b + b * lens[k] / mean)
        s = 0
        for w in tokenizer(query):
            if freq[w]:
                weight = math.log1p((n - df[w] + 0.5) / (df[w] + 0.5))
                s += weight * freq[w] * (1 + k1) / (freq[w] + c)
        if s > 0:
            scores[k] = s
    return sorted(scores.items(), key=lambda item: -item[1])


def run():
    group = journal()
    assert sum(map(len, group.values())) == 14
    assert sum(days(r) is not None for rr in group.values() for r in rr) == 13
    checks = {p: inspect_paper(rr) for p, rr in group.items()}
    assert [p for p, (issues, _) in checks.items() if not issues] == ["P1", "P2", "P7"]
    assert [m for _, m in checks.values()] == [7.5, 8.5, 7.5, 8, 6.5, 4, 8.5, None]
    assert checks["P8"] == (["6.1", "6.5"], None)
    for p, (issues, mean) in checks.items():
        print(p, "—" if mean is None else float(mean), ", ".join(issues) or "допуск")
    a, b = group["P1"]
    assert inspect_paper([a, a])[0] == ["6.1", "6.5"]
    assert inspect_paper([a, dict(b, сдано="")])[0] == ["6.5"]
    assert inspect_paper([a, dict(b, сдано="2026-09-22")])[0] == []
    assert inspect_paper([a, dict(b, сдано="2026-09-23")])[0] == ["6.6"]
    assert inspect_paper([dict(r, ответ_авторов="да") for r in group["P6"]])[0] == []
    try:
        grade(dict(a, шкала="0"))
    except ValueError:
        pass
    else:
        raise AssertionError("недопустимая шкала пропущена")

    graph = links()
    depth = list(layers(graph, "R65"))
    found = {v for layer in depth for v in layer}
    assert Counter(v[0] for v in found) == {"R": 3, "T": 8, "S": 3}
    assert len(graph) == 31 and len(found) == 14 and len(depth[0]) == 4
    path = "R65 R64 R63 T07 T06 S03 S01".split()
    assert all(y in graph[x] for x, y in zip(path, path[1:]))
    assert list(layers({"a": ["b"], "b": ["a"]}, "a")) == [["b"]]
    print("Зависимости R65 по слоям", depth)
    texts = {k: r["название"] + ". " + r["формулировка"] for k, r in rules().items()}
    best = [(k, round(s, 2)) for k, s in bm25(texts, QUESTION)[:6]]
    assert best == [("R65", 6.02), ("R53", 3.01), ("R64", 2.81), ("R51", 2.73),
                    ("R52", 2.65), ("R61", 2.61)]
    assert set(words(texts["R53"])) & set(words(QUESTION)) == {"5", "6"}
    print("По отдельным цифрам", best)
    alt = bm25(texts, QUESTION, tokenizer=lambda x: words(x, True))
    print("С целыми номерами", [(k, round(s, 2)) for k, s in alt[:6]])
    assert alt[0][0] == "R65" and all(k != "R53" for k, _ in alt)
    # Квадраты медианы и половины стороны равностороннего треугольника.
    assert 1 - Fraction(1, 2) ** 2 == Fraction(3, 4) != Fraction(1, 4)
    print("В треугольнике со сторонами 1 квадрат медианы равен 3/4, C3 ложно.")

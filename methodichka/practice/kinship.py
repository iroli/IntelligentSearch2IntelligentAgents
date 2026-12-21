"""Все промежуточные вершины длины два. При сверке с RDF нужен только rdflib."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random

from retrieval import DATA

FILE = DATA / "graph/kinship.json"
BASE = "http://kurs.vmk.msu/hp#"
SKIP = {"вид", "статус_крови", "пол", "действует_в", "упоминается_в", "появляется_в",
        "действует_в_романе", "глава_романа", "источник", "правка",
        "брат_или_сестра", "дед_или_бабушка_в_вики"}
ELDER = ("родитель", "родитель")
SIBLING = ("родитель", "^родитель")


def valid(row):
    relation = ELDER if row["case"][0] == "elder" else SIBLING
    return {middle for a, middle, b in row["paths"] if (a, b) == relation}


def make(source):
    import rdflib
    g = rdflib.Graph().parse(source)
    parent = defaultdict(set)
    kids = defaultdict(set)
    adj = defaultdict(set)
    for s, p, o in g:
        if not all(isinstance(n, rdflib.URIRef) and str(n).startswith(BASE) for n in (s, p, o)):
            continue
        a, link, b = (str(n).removeprefix(BASE) for n in (s, p, o))
        if link not in SKIP:
            adj[a].add((b, link))
            adj[b].add((a, "^"+link))
        if link == "родитель":
            parent[a].add(b)
            kids[b].add(a)
    cases = []
    for p, group in kids.items():
        names = sorted(group)
        cases.extend(("sibling", a, p, b) for a, b in zip(names, names[1:]))
    for a, par in parent.items():
        for p in par:
            cases.extend(("elder", a, p, b) for b in parent.get(p, []))
    # Сортируем до перестановки. Иначе один seed не определяет выборку.
    cases.sort()
    Random(5).shuffle(cases)
    result = []
    for kind, a, p, b in cases[:40]:
        paths = sorted([link, mid, step] for mid, link in adj[a] for end, step in adj[mid] if end == b)
        result.append({"case": [kind, a, p, b], "paths": paths})
    return result


def audit(data):
    groups = Counter()
    for row in data:
        kind, a, p, b = row["case"]
        mids = valid(row)
        assert p in mids and a != b and row["paths"]
        groups[kind] += 1
        groups["Several"] += len(mids) > 1
        relation = ELDER if kind == "elder" else SIBLING
        groups["Wrong"] += any((a, b) != relation for a, _, b in row["paths"])
    return groups


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--course", type=Path, help="каталог материалов курса")
    p.add_argument("--write", type=Path, help="сохранить срез в новый файл")
    opt = p.parse_args()
    if opt.write and not opt.course:
        p.error("для создания набора укажите --course")
    if opt.course:
        data = make(opt.course / "lecture_12/data/hp_graph.ttl")
        if opt.write:
            with opt.write.open("x", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
                f.write("\n")
        else:
            assert data == json.loads(FILE.read_text(encoding="utf-8"))
    else:
        data = json.loads(FILE.read_text(encoding="utf-8"))
    print("Число примеров", dict(audit(data)))
    print("Несколько родителей", next((r for r in data if len(valid(r)) > 1), None))


if __name__ == "__main__":
    main()

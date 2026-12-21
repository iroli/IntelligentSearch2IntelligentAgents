"""От слов к выдаче. Повторный расчёт по четырём корпусам."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from retrieval import Index, STOP, analyse, evaluate, ids, load, metrics, ndcg, tokens


def rank_all(index, questions, method="bm25f", **kwargs):
    return {qid: ids(index.search(text, method, **kwargs)) for qid, (text, _) in questions.items()}


def compare(name="review", folder=None, details=False):
    docs, qs, weights = load(name, folder)
    full = Index(docs, weights)
    raw = Index(docs, weights, stage=0)
    scores = {}
    print(f"\n{folder or name}  |  {len(docs)} документов  |  {len(qs)} запросов")
    print("                      P@5    R@5 MRR@10 MAP@10 nDCG@10")
    for idx, method in ((full, "tfidf"), (full, "bm25"), (full, "bm25f"),
                        (raw, "bm25"), (raw, "bm25f")):
        rankings = rank_all(idx, qs, method)
        key = ("токены " if idx is raw else "основы ") + method
        scores[key] = evaluate(rankings, qs)
        print(f"{key:<18}", *(f"{x:6.3f}" for x in scores[key]))
    if details:
        print("\nBM25F с основами по запросам")
        for q, output in rank_all(full, qs).items():
            print(q, f"{ndcg(output, qs[q][1], 10):.3f}", *output)
    return scores


def run():
    docs, qs, weights = load()
    for stage, expected in enumerate([239, 223, 173]):
        idx = Index(docs, weights, stage)
        assert len(idx.inv) == expected
        print("Этап", stage, "словарь", len(idx.inv), "средняя длина", round(idx.avg, 1))
    assert "не" not in STOP and "не" in idx.pipe("не менее двух")
    assert "ее" not in STOP and "её" in STOP
    assert tokens("6.5 ИИ-инструмент") == ["6.5", "ии", "инструмент"]
    assert idx.intersection("рецензия срок") == ["R66"]
    assert idx.intersection("в и") == [] and idx.search("пустой индекс") == []
    assert sum(map(len, idx.inv.values())) == 305
    assert [len(idx.inv[w]) for w in ("реценз", "решен", "стат", "срок")] == [8, 5, 18, 1]
    assert Counter(idx.pipe("рецензент оценивает статью")) == Counter(idx.pipe("статья оценивает рецензента"))
    assert idx.pipe("статья стать принятие принимает") == ["стат", "стат", "принят", "принима"]
    for k1, b in product([.5, 1.5, 3.], [0., .75, 1.]):
        result = idx.search("требования к статье", "bm25", 3, k1, b)
        assert ids(result) == ["S05", "S01", "S08"]
    assert sum(len(g) for _, g in qs.values()) == 42
    assert len({d for _, g in qs.values() for d in g}) == 24
    q, g = qs["q02"]
    for method, expected in (
        ("tfidf", [("R65", .482), ("S01", .395), ("S05", .193), ("T10", .111), ("S08", .100)]),
        ("bm25", [("S01", 7.952), ("R65", 7.456), ("S05", 3.116), ("T10", 2.625), ("S03", 2.256)]),
        ("bm25f", [("R65", 10.498), ("S01", 8.249), ("S05", 3.396), ("T10", 3.343), ("S03", 2.442)]),
    ):
        ranked = idx.search(q, method)
        assert ranked[:5] == expected
        print(method, ranked[:5])
        if method == "tfidf":
            assert metrics(ids(ranked), g)[:4] == (.4, .4, 1., .3)
        else:
            for d, score in ranked[:3]:
                parts = idx.explain(q, d, method)
                assert round(sum(parts.values()), 3) == score
                print(d, {w: round(v, 3) for w, v in parts.items()})
    assert round(ndcg(ids(ranked), g, 3), 3) == .469
    assert round(ndcg(["S01", "S05", "R65"], g, 3), 3) == .235
    for method in ("bm25", "bm25f"):
        repeat = "срок срок"
        assert idx.search(repeat, method)[0][1] == round(sum(idx.explain(repeat, "R66", method).values()), 3)
    assert metrics(["a", "b"], {"a": 1}, 2, 2) == (.5, 1., 1., 1., 1.)
    assert round(metrics(["b", "a"], {"a": 1}, 2, 2)[4], 3) == .631
    assert metrics([], g) == (0.,) * 5
    try:
        metrics(["R65", "R65"], g)
    except ValueError:
        pass
    else:
        raise AssertionError("Повтор документа дал два попадания")

    split = Index(docs, weights, pipe=lambda s: analyse(s.replace(".", " ")))
    assert split.search(q, "tfidf")[0] == ("S01", .472)
    assert [round(split.idf[w], 3) for w in ("6", "5")] == [1.237, 1.642]
    # Удвоенное поле как часть одного текста и BM25F. В первом случае общая поправка на длину.
    repeated = {d: {"т": " ".join([r["название"], r["название"], r["формулировка"]])}
                for d, r in docs.items()}
    flat = Index(repeated, {"т": 1.})
    for query, _ in qs.values():
        assert flat.search(query, "bm25", k=31, b=0) == idx.search(query, "bm25f", k=31, b=0)
    assert flat.search(q, "bm25", b=.75)[0] == ("R65", 10.316)
    assert flat.search(q, "bm25", k=3, b=1)[2][0] == "S05"
    assert idx.search(q, "bm25f", k=3, b=1)[2][0] == "T10"
    merge = Index(docs, weights, pipe=lambda s: ["принят" if w == "принима" else w for w in analyse(s)])
    assert merge.search(q, "bm25")[0] == ("R65", 8.089)
    assert idx.search("срок рецензирования")[0] == ("R66", 6.878)
    toy = Index({"d1": {"т": "Рецензия содержит оценку и замечания."},
                 "d2": {"т": "Замечание рецензии указывает на фрагмент статьи."},
                 "d3": {"т": "Статья содержит аннотацию, ключевые слова и список литературы. "
                              "Рецензия на статью назначается редколлегией."}}, {"т": 1.})
    assert list(toy.length.values()) == [4, 5, 11]
    assert toy.search("замечание рецензии", "bm25") == [("d1", .736), ("d2", .680), ("d3", .103)]

    scores = compare()
    assert list(scores.values())[:4] == [
        (.338, .665, .938, .631, .768), (.338, .665, .865, .617, .735),
        (.338, .665, .906, .633, .753), (.250, .512, .762, .478, .619)]
    ranks = rank_all(idx, qs)
    assert sum(row[0] in qs[q][1] for q, row in ranks.items()) == 14
    assert sum(d in qs[q][1] for q, row in ranks.items() for d in row[:5]) == 27
    assert evaluate(rank_all(Index(docs, weights, 1), qs), qs)[-1] == .637
    no = qs["q05"][0]
    assert set(analyse(no)).isdisjoint(idx.freq["R66"])
    assert ids(idx.search(qs["q15"][0], k=31))[12] == "R61"
    expanded = no + " рецензия заключение день срок"
    ranks["q05"] = ids(idx.search(expanded))
    assert ranks["q05"][0] == "R66"
    assert evaluate(ranks, qs) == (.35, .727, .969, .695, .816)
    print("Меняем только q05 после разбора ошибки", evaluate(ranks, qs))

    geo, questions, fields = load("geometry")
    ix = Index(geo, fields)
    assert ids(ix.search(questions["a02"][0])) == ["A29"]
    assert ids(ix.search(questions["a03"][0]))[0] == "A14"
    assert not {"A01", "A05", "A13"}.intersection(ids(ix.search(questions["a03"][0], k=30)))
    assert compare("geometry")["основы bm25"][-1] == .796
    text, questions, fields = load("onegin")
    ix = Index(text, fields)
    f = Counter(w for rec in text.values() for w in tokens(rec["текст"]))
    assert (sum(f.values()), len(f), sum(n == 1 for n in f.values())) == (22567, 8357, 5862)
    assert sum(n for _, n in f.most_common(461)) < 22567 / 2 <= sum(n for _, n in f.most_common(462))
    assert len(ix.inv) == 4881 and len(ix.inv["татья"]) == 61
    z = questions["o10"][0]
    assert ids(ix.search(z))[5] == "6.IV"
    assert round(ix.explain(z, "4.XV", "bm25f")["так"], 3) == 5.15
    assert round(ix.explain(z, "4.XV", "bm25")["так"], 3) == 5.142
    for method in ("bm25", "bm25f"):
        print("О Зарецком", method, ix.search(z, method, k=6))
    assert ids(Index(text, fields, stage=3).search(z))[4] == "6.IV"
    duel = ids(ix.search(questions["o11"][0], k=360))
    assert (duel[0], duel[1], duel[16]) == ("6.XXVI", "6.IX", "6.XXX")
    assert ids(ix.search(questions["o16"][0], k=360))[111] == "4.XII"
    assert compare("onegin")["основы bm25f"] == (.263, .633, .823, .633, .689)
    data, questions, fields = load("credit")
    first = questions["s01"][0]
    assert ids(Index(data, fields, stage=0).search(first, "bm25"))[0] == "R31"
    assert ids(Index(data, fields, stage=2).search(first, "bm25"))[4] == "R31"
    test = compare("credit")
    assert test["основы bm25"][-1] == .763 < test["токены bm25"][-1] == .809


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--kg", type=Path, help="собственные corpus.csv и queries.csv")
    parser.add_argument("--per-query", action="store_true")
    a = parser.parse_args()
    if a.kg or a.per_query:
        compare(folder=a.kg, details=a.per_query)
    else:
        run()

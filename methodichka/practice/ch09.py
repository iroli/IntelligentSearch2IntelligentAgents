"""Гибридный поиск. От проверяемой гипотезы к поиску ошибки в ответе."""
import math
from collections import Counter
from statistics import fmean

from claims_demo import (NO, UNKNOWN, UNCHECKED, YES, answers_in, decide, edges, journal_result,
                         replay)
from fusion import (CONSTANTS, DATASETS, MAIN, METHODS, channels, chorus, dataset, gains, ids,
                    merge, pools, position, read, report, selection)
from graph_search import Onegin
from rag_audit import answers, citations, context_scores, key_check, review, stems
from rerank_demo import rerank
from retrieval import DATA, Index, load, ndcg, read_csv


def check_lists():
    graph = Onegin()
    for name in DATASETS:
        docs, questions, runs = dataset(name)
        source, _, weights = load("review" if name == "reg" else "onegin")
        index = Index(source, weights)
        assert set(docs) == set(source)
        for q, (text, rel) in questions.items():
            assert ids(index.search(text, k=100)) == ids(runs["BM25F"][q])
            if "граф" in runs:
                assert graph.search(text, 100) == ids(runs["граф"][q])
        if name == "onegin":
            all_docs = ids(index.search(questions["o16"][0], k=360))
            assert len(all_docs) == 130 and position(all_docs, questions["o16"][1]) == 112
            # Для двух других каналов оставляем их исходные списки.
            r = channels(runs, "o16")
            r["BM25F"] = index.search(questions["o16"][0], k=360)
            assert ids(r["BM25F"]) == all_docs
            assert ids(merge(r, k=0))[0] == "4.XII"
            for k in [1, 60]:
                assert ids(merge(r, k=k))[:2] == ["3.XXXVI", "4.XII"]
            for n in (100, 111, 112, 130):
                leaders = merge(r, depth=n)[:2]
                assert ids(leaders) == (["3.XXXVI", "4.XII"] if n < 112 else ["4.XII", "3.XXXVI"])
                assert abs(dict(leaders)["4.XII"] - (1/61 + 1/66 + (1/172 if n >= 112 else 0))) < 1e-12
                print("o16, глубина BM25F", n, "первые две строфы", leaders)
        expected = {"onegin": (.689, .649, .253, .857), "qa": (.431, .478, .058, .575),
                    "reg": (.753, .916, .924)}[name]
        order = [c for c in MAIN if c in runs]
        single = [[ndcg(ids(runs[c][q]), g, 10) for c in order] for q, (_, g) in questions.items()]
        results = tuple(round(fmean(col), 3) for col in zip(*[v+[max(v)] for v in single]))
        assert results == expected
        print(name, "каналы и выбор по разметке", results)
        if name == "qa":
            lengths = [len(r) for r in runs["граф"].values() if r]
            assert len(lengths) == 14 and fmean(lengths) == 24
            assert [q for q, (_, g) in questions.items()
                    if position(ids(runs["граф"][q]), g)] == ["a04", "a06", "a07", "a12"]


def fusion():
    row = [("D1", .3), ("D2", .3)]
    assert gains(row, "z") == [0., 0.]
    assert gains(row, "minmax") == gains(row, "dbsf") == [1., 1.]
    assert merge({"empty": []}) == []
    assert merge({"A": [("a", 3), ("b", 1)], "B": [("b", 4)]})[0][0] == "b"
    for bad in [lambda: merge({"X": [("x", float("nan"))]}), lambda: merge({"X": row+row}),
                lambda: merge({"X": row}, weights={"X": 0}), lambda: gains(row, "rrf", -1)]:
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("Ошибочный вход принят")
    for name in DATASETS:
        _, qs, runs = dataset(name)
        stats = {}
        for method in METHODS:
            all_ranks = {q: ids(merge(channels(runs, q), method, by_rank=method == "rrf")) for q in qs}
            stats[method] = report(qs, all_ranks)
        k0 = {q: ids(merge(channels(runs, q), k=0)) for q in qs}
        scores = tuple(v[0] for v in stats.values()) + (report(qs, k0)[0],)
        assert scores == {"onegin": (.731, .774, .737, .707, .765, .780),
                          "qa": (.356, .424, .489, .380, .392, .515),
                          "reg": (.851, .861, .909, .849, .840, .886)}[name]
        simple = selection(qs, runs, digits=3)
        both = selection(qs, runs, constants=CONSTANTS)
        new = selection(qs, runs, method="minmax")
        values = tuple(round(x, 3) for x in [simple["resubstitution"], simple["test"][0],
                                           both["resubstitution"], both["test"][0], new["test"][0]])
        assert values == {"onegin": (.830, .792, .833, .781, .778), "qa": (.492, .382, .543, .484, .488),
                          "reg": (.915, .915, .916, .910, .909)}[name]
        print(name, "слияние и k=0", scores, "подбор", values)
    _, qs, runs = dataset("onegin")
    assert chorus(qs, runs) == ({1: (10, 211), 2: (19, 49), 3: (6, 12)}, {MAIN[0]: 1, MAIN[1]: 1, MAIN[2]: 8}, 24)
    r = channels(runs, "o12")
    ranks = merge(r)
    goal = ["5.XII", "5.XI", "5.XIV", "5.XV", "5.XIII"]
    assert ids(ranks[:5]) == goal and set(goal) == set(qs["o12"][1])
    assert abs(ranks[0][1] - (1/63+2/62)) < 1e-12
    assert round(dict(merge(r, method="minmax"))["5.XII"], 3) == 2.641
    assert ndcg(ids(ranks), qs["o12"][1], 10) == 1
    for (d, score), reference in zip(ranks, [(3, 2, 2), (9, 1, 1), (1, 7, 4), (4, 37, 5), (12, 54, 3)]):
        places = tuple(ids(v).index(d)+1 for v in r.values())
        assert places == reference and abs(score-sum(1/(60+i) for i in places)) < 1e-12
        print(d, places, f"{score:.5f}")
    for method, losses in [("rrf", (4, 7)), ("minmax", (1, 6))]:
        counted = Counter()
        for q, (_, g) in qs.items():
            listing = channels(runs, q)
            merged = ndcg(ids(merge(listing, method)), g, 10)
            baseline = [ndcg(ids(v), g, 10) for v in listing.values()]
            counted["single"] += merged < baseline[0] - 1e-9
            counted["oracle"] += merged < max(baseline) - 1e-9
        assert tuple(counted.values()) == losses


def second_stage():
    refs = read("rerank_numbers.json")
    m3 = read("m3.json")
    results = {}
    for file in ("multi", "en"):
        model = read(file+".json")
        assert len(model["tokens"]) == (9 if file == "multi" else 23)
        results[model["kind"]] = model["scores"]
    for method, weights in [("M3-токены", (0, 0, 1)), ("M3-три", (.4, .2, .4))]:
        results[method] = {n: {q: {d: sum(x*y for x, y in zip(v, weights)) for d, v in docs.items()}
                              for q, docs in rows.items()} for n, rows in m3.items()}
    total = 0
    for name in DATASETS:
        _, qs, runs = dataset(name)
        lists = {q: pools(runs, q) for q in qs}
        for label, record in refs[name]["пулы"].items():
            before = {q: v[label] for q, v in lists.items()}
            assert report(qs, before, 20)[1] == record["R@20_пула"]
            for model, data in results.items():
                for q in qs:
                    assert set(data[name][q]) == set().union(*lists[q].values())
                    assert all(math.isfinite(v) for v in data[name][q].values())
                after = {q: rerank(docs, data[name][q]) for q, docs in before.items()}
                expected = record["переранжирование"][model]
                value = report(qs, after, 3)
                assert value == (expected["NDCG@10"], expected["R@3"]), (name, model, label, value)
                assert all(set(after[q]) == set(before[q]) for q in qs)
                if model in ("mMiniLM", "MiniLM-англ"):
                    per_q = {q: round(ndcg(after[q], g, 10), 3) for q, (_, g) in qs.items()}
                    assert per_q == expected["по_запросам"]
                total += len(after)
                if name == "qa" and model == "mMiniLM" and "граф" not in label:
                    items = read("rag8_numbers.json")["по_вопросам"][label.split()[0]+" → mMiniLM"]
                    assert all(item["контекст"] == after[item["вопрос"]][:3] for item in items)
                    if label == MAIN[1]:
                        assert sum(position(r, qs[q][1]) is None for q, r in before.items()) == 5
                        for q, pos in [("a11", (6, 1)), ("a15", (9, 4))]:
                            assert tuple(position(t[q], qs[q][1]) for t in (before, after)) == pos
    print("Перестановок во втором этапе", total)
    assert total == 512


def judge():
    rows = review()
    for (key, entries), expected in zip(rows.items(), [
            [0, 0, 13, 0, 3], [9, 3, 0, 1, 3], [9, 3, 0, 0, 4],
            [1, 6, 2, 0, 7], [8, 3, 0, 2, 3], [2, 4, 1, 3, 6]]):
        c = Counter(r["outcome"] for r in entries.values())
        assert [c[k] for k in ("эталон", "иная", "выдумка", "отказ", "остаток")] == expected
        assert sum(c.values()) == 16
    assert rows["rag_bge"]["q05"]["answer"] == "21"
    assert rows["rag_bge_noans"]["q05"]["document"] == "R91"
    for method, count, good in [("rag_bge", 10, 9), ("rag_bge_noans", 4, 0)]:
        assert sum(bool(r["document"]) for r in rows[method].values()) == count
        assert sum(r["right"] for r in rows[method].values()) == good
    known, _, _ = dataset("onegin")
    returned = ["8.XXII", "3.XXXVI", "8.XLIII"]
    for text, outcome in [("ответ [3.XXXVI]", True), ("без сносок", False), ("[3.XXXVI] [4.XII]", False),
                          ("[3.XXXVI] [ошибка]", False), ("[3.XXXVI] [", False), ("[5.XLIV]", False)]:
        assert citations(text, returned, known)[0] is outcome
    assert context_scores(["a", "b", "c"], {"b": 1, "c": 1, "d": 1}) == ((.5+2/3)/2, 2/3)
    assert not key_check("Евгений", "")[0] and key_check("Имя не названо", "")[0]
    annotated = read("reading.json")
    assert len(annotated["по_вопросам"]) == 16
    for method, scores, diff in answers():
        items = read("rag8_numbers.json")["по_вопросам"][method]
        matched = {row["вопрос"] for row in items if row["верно"]}
        passed = set(annotated["засчитано"][method])
        assert not diff and passed <= matched and len(matched) == scores[3] and sum(scores[3:]) == 16
        print(method, scores, "при чтении по смыслу", len(passed))
    print("Проверка графа с допущением и без него", replay())
    people = answers_in(edges(), "секундант", "Онегин")
    assert people == {"Гильо"}
    assert decide(None, people) == UNCHECKED
    assert decide("Гильо", people) == YES
    for single, distinct in [(True, False), (False, True), (True, True)]:
        assert decide("Зарецкий", people, single=single, distinct=distinct) == (NO if single and distinct else UNKNOWN)
    assert stems("Татьяна") != stems("Татьяну")
    errors, claims = journal_result()
    assert {p for p, s in errors.items() if not s} == {"P1", "P2", "P7"}
    for who, results in claims.items():
        assert len(results) == 8
        lacking = set(errors) - {r["id"] for r in results}
        assert lacking == ({"P6"} if who.startswith("Ollama") else set())
        assert sum(r["status"] for r in results) == (7 if lacking else 8)
        assert not any(r["supported"] is False for r in results)


def credit():
    data = read("relations.json")
    questions = {}
    for row in read_csv(DATA/"credit/relations.csv"):
        g = {x.split(":")[0]: 2 for x in row["релевантные"].split(";")}
        questions[row["id"]] = row["запрос"], g
    for name, ranks in data["ranks"].items():
        assert list(report(questions, ranks)) == data["quality"][name]
    for q, (_, g) in questions.items():
        assert set(data["graph"][q]) == set(g)
    assert sum(x[MAIN[2]] > max(x[MAIN[0]], x[MAIN[1]]) for x in data["scores"].values()) == 7
    from project_answers import inputs, audit, outcome
    docs = load("credit")[0]
    ranked = read("rel-ranked.json")
    after = {q: rerank(data["ranks"]["rrf"][q], ranked["scores"][q]) for q in questions}
    assert after == ranked["ranked"] and all(w[:2] == [0, 0] for k, w in data["weights"]["rrf"].values())
    for name, output in (("words", data["ranks"]["BM25F"]), ("rrf", data["ranks"]["rrf"]), ("ranked", after)):
        metrics, counts = audit(*inputs(docs, questions, output, True), DATA/"hybrid"/f"rel-{name}.jsonl")
        if name == "words":
            assert metrics == [.229, .312] and counts == {"промах поиска": 5, "ошибка ответа": 3}
        else:
            assert metrics == [1., 1.] and counts == {"по ключу": 8}
    assert outcome("НЕТ ДАННЫХ.", ["D"], True, 1.) == "отказ"
    assert outcome("Два.", ["два", "2"], False, 1.) == "по ключу"
    assert outcome("D,D", ["D"], True, 0.) == "промах поиска"
    assert outcome("не два", ["два", "2"], False, 1.) == "ошибка ответа"


def run():
    check_lists()
    fusion()
    second_stage()
    judge()
    credit()

"""Связывание, поиск, модульность, полнота пути, аудит графа и ответов."""
from fractions import Fraction
import json
from statistics import mean

from graph_audit import (GRAPH, RUBRIC, check_reports, costs, pairs, score_extraction, sixth,
                         verify_extraction)
from graph_search import Onegin, extra, modularity, pagerank, project, stems
from reports_demo import QUESTIONS, rankings
from retrieval import Index, ids, ndcg
from vectors import dense


def retrieval(o):
    text = Index(o.docs, o.weights)
    vector = dense()
    linked, collected, rows = set(), set(), []
    # Объект вопроса для восьми явных упоминаний. Для o16 проверяем входной узел до обхода.
    targets = {"o01": "Дядя", "o06": "письмо_Татьяны", "o09": "Москва", "o10": "Зарецкий",
               "o11": "дуэль", "o12": "сон_Татьяны", "o15": "Петербург", "o16": "письмо_Татьяны"}
    winners = []
    for qid, (q, grades) in o.sample.items():
        nodes = o.path(q)
        if nodes:
            linked.add(qid)
        inputs, scores = o.candidates(q if qid != "o16" else "письмо Татьяны", events_only=qid == "o16")
        if qid in targets:
            assert targets[qid] in inputs
            if targets[qid] == inputs[0]:
                winners.append(qid)
        docs = o.search(q)
        if docs:
            collected.add(qid)
        assert len(set(docs)) == len(docs) and set(docs) <= set(o.docs)
        w = ids(text.search(q))
        ppr = o.ppr(o.candidates(q)[0])[0]
        vals = [ndcg(r, grades, 10) for r in [w, vector[qid], docs, ppr]]
        rows.append(vals + [max(vals[:3])])
        print(qid, *[f"{x:.3f}" for x in vals], *docs)
    assert linked == set(targets) and collected == {"o06", "o10", "o11", "o12", "o16"}
    assert winners == ["o01", "o06", "o09", "o10", "o15", "o16"]
    print("Первый кандидат верен", winners)
    out = [round(mean(v), 3) for v in zip(*rows)]
    print("Среднее для слов, векторов, графа, PageRank и наилучшего из первых трёх", out)
    assert out == [.689, .649, .253, .070, .857]
    assert docs == ["4.XII", "4.XIII", "4.XIV", "4.XV", "4.XVI"]
    assert o.search("ответ Татьяны на письмо Онегина") == ["8.XL"+s for s in ["II","III","IV","V","VI","VII","VIII"]]
    assert o.search("Я вас люблю к чему лукавить") == []
    assert o.candidates("письмо Онегина", True, False)[1] == {"письмо_Онегина": .67, "письмо_Татьяны": .67}
    assert o.candidates("письмо Онегина", True)[1]["письмо_Онегина"] == 1.17
    assert o.candidates("письмо Онегина", True, False)[0] == ["письмо_Онегина", "письмо_Татьяны"]
    for phrase in ["ответ Татьяны на письмо Онегина", "ответ Онегина на письмо Татьяны"]:
        assert o.search(phrase, authors=False) == o.search(phrase)
    changed = [i for i, (q, _) in o.sample.items() if o.search(q, authors=False) != o.search(q)]
    assert changed == ["o11"]
    question, labels = o.sample["o11"]
    duel = [o.search(question, authors=b) for b in [True, False]]
    assert duel[0][0] == duel[1][-1] == "6.IX" and duel[0][1:] == duel[1][:-1]
    gains = [round(ndcg(row, labels, 10), 3) for row in duel]
    assert gains == [.691, .924]
    print("Изменился только запрос", *changed, "с учётом автора и без", *gains)
    assert "письмо_Онегина" not in o.candidates("письмо Татьяны", True)[0]
    assert stems("Татьяны") != stems("Татьяне")
    # Разметка события ссылается на два номера внутри общей записи.
    custom = extra()
    q, near = custom["x01"]
    chain = o.path(q)
    assert chain == ["гибель_Ленского", "дуэль", "вызов", "ссора_на_балу", "именины"]
    raw = o.collect(chain, 20, raw=True)
    docs = o.collect(chain, 20)
    assert len(raw) == 11 and set(raw)-set(o.docs) == {"5.XLIII", "5.XLIV"}
    assert len(docs) == 9 and len(o.covered(chain, docs)) == 5
    assert len(o.covered(chain, docs[:8])) == 4
    assert near.index("5.XLI") == 8 and o.covered(chain, near[:11]) == ["ссора_на_балу"]
    assert not o.covered(chain, ids(text.search(q, k=11)))
    for detail in [True, False]:
        d, score, steps = o.ppr(o.candidates(q)[0], specific=detail)
        assert abs(sum(score.values()) - 1) < 1e-12 and steps == 55
        assert len(o.covered(chain, d[:6])) == 3 and len(o.covered(chain, d)) == 4
        pair = tuple(round(score[s], 4) for s in ("Ленский", "гибель_Ленского"))
        assert pair == ((.0858, .1822) if detail else (.1465, .1126))
        assert d.index("6.IX") == (6 if detail else 1)
        print("Специфичность", detail, "первые 10", *d)
    assert o.ppr([])[0] == []
    p, _ = pagerank(["x", "y"], {}, {"x": 1.})
    assert p == {"x": 1, "y": 0}
    # Единица вероятности при перезапуске возвращается в x.
    for a in (0., .5, .85, .97):
        p, _ = pagerank(["x", "y"], {("x", "y"): 1}, {"x": 1.}, alpha=a)
        errors = abs(p["x"] - 1/(1+a)) + abs(p["y"] - a/(1+a))
        assert errors <= a/(1-a)*1e-12 + 2e-15
    try:
        pagerank(["x", "y"], {("x", "y"): 1}, {"x": 1.}, alpha=1)
    except ValueError:
        pass
    else:
        raise AssertionError("Без перезапуска последовательность чередует две вершины")
    # Изменяем копию в памяти, не файл графа.
    loop = ("гибель_Ленского", "привелоК", "именины")
    o.facts.add(loop)
    assert o.path(q) == chain
    o.facts.remove(loop)
    vec = rankings()
    for key, total, sizes in [("l", 5, [0, 3, 4, 5]), ("t", 3, [1, 1, 1, 3])]:
        question = QUESTIONS[key]
        chain = o.path(question)
        methods = [vec[key][:6], o.ppr(o.candidates(question)[0], k=6)[0], o.search(question, 6),
                   o.interleave(chain, 6)]
        assert len(chain) == total and all(len(t) == len(set(t)) == 6 for t in methods)
        reached = [len(o.covered(chain, d)) for d in methods]
        assert reached == sizes
        print(key, "покрытие при шести документах", reached, "из", total, "чередование", methods[-1])


def groups(o):
    toy = {(a, b): 1 for base in [0, 4] for a in range(base, base+4) for b in range(a+1, base+4)}
    toy[3, 4] = 1
    assert len(toy) == 13
    assert abs(modularity(toy, [range(4), range(4, 8)]) - 11/26) < 1e-12
    assert modularity(toy, [range(8)]) == 0.
    w = project(o.facts)
    unit = project(o.facts, False)
    low, high = o.groups["1"], o.groups["2"]
    assert len(o.nodes) == 26 and len(o.events) == 12
    assert len(w) == 69 and sum(w.values()) == 87
    inside = {pair: n for pair, n in w.items() if any(set(pair) <= set(g) for g in low)}
    assert len(inside) == 39 and sum(inside.values()) == 51
    assert not any(a in low[1] and b in low[3] or a in low[3] and b in low[1] for a, b in w)
    assert all(set().union(*map(set, partition)) == set(o.nodes) for partition in o.groups.values())
    assert not all(any(set(g) <= set(h) for h in low) for g in high)
    assert [set(g) & o.events for g in low] == [set(s) for s in RUBRIC["events"].values()]
    values = [modularity(w, low), modularity(unit, low), modularity(unit, o.groups["unweighted"]),
              modularity(w, high), modularity(w, high, 2)]
    assert [round(x, 3) for x in values] == [.323, .295, .304, .284, .119]
    print("Модульность", [round(x, 6) for x in values])
    _, q = extra()["x03"]
    for k, count in [(5, 1), (10, 3), (20, 4)]:
        assert not o.covered(o.events, q[:k])
        assert sum(bool(o.covered(g, q[:k])) for g in low) == count


def extraction(o):
    sample, gold = sixth(o)
    assert (len(sample), len(gold), len(pairs(gold))) == (10, 23, 16)
    items = verify_extraction(GRAPH / "extract.jsonl")
    assert costs(items, lambda key: True)[:3] == (42, 28484, 11215)
    for pass_n, goal in [(1, (71, 15, 60, (3, 7, 16), (2, 26, 23))),
                         (2, (98, 17, 91, (4, 8, 16), (2, 33, 23)))]:
        report = score_extraction(items, o, pass_n)
        assert len(report["nodes"]) == 6 and not report["invalid"]
        assert tuple(report[k] for k in ["names", "mapped", "not_scored", "pairs", "facts"]) == goal
        print("Проход", pass_n, "P и R по парам", report["pair_pr"], "и по фактам", report["fact_pr"])
    assert report["pair_pr"] == (Fraction(1, 2), Fraction(1, 4))
    assert ("Онегин", "муж", "Онегин") in report["extra"]


def prediction(o):
    held = json.loads((GRAPH / "prediction.json").read_text(encoding="utf-8"))
    assert len(set(map(tuple, held["held"]))) == 13 and set(map(tuple, held["held"])) <= o.facts
    from collections import Counter
    from random import Random
    test = list(map(tuple, held["held"]))
    assert test == sorted(Random(42).sample(sorted(o.facts), 13))
    freq = Counter(c for _, _, c in o.facts - set(test))
    positions = [1 + sum(freq[x] > freq[c] for x in o.nodes)
                 + (sum(freq[x] == freq[c] for x in o.nodes) - 1) / 2 for _, _, c in test]
    assert positions == held["частота"]
    assert all(r["direct"] == 0 and r["sister"] == 1 for r in held["DistMult"])
    assert all(r["direct"] > 0 for r in held["TransE"])
    for model, expected in [("частота", (.3199, .3846)), ("TransE", (.3743, .5692)),
                            ("DistMult", (.2681, .2923))]:
        ranks = held[model] if model == "частота" else [x for row in held[model] for x in row["ranks"]]
        assert len(ranks) == (13 if model == "частота" else 65)
        assert min(ranks) >= 1 and max(ranks) <= 26
        values = round(mean(1/r for r in ranks), 4), round(mean(r <= 3 for r in ranks), 4)
        assert values == expected
        print(model, values)
    # Смена направления связи, h=(1,0), t=(0,1), r=(-1,1)
    h, r, t = (1, 0), (-1, 1), (0, 1)
    transe = lambda a, b: -sum(abs(i+j-k) for i, j, k in zip(a, r, b))
    distmult = lambda a, b: sum(i*j*k for i, j, k in zip(a, r, b))
    assert transe(h, t) == 0 and transe(t, h) == -4 and distmult(h, t) == distmult(t, h) == 0


def run():
    o = Onegin()
    retrieval(o)
    groups(o)
    extraction(o)
    prediction(o)
    responses(o)
    kin()


# Решения о соответствии текстов критериям вынесены в читаемую ручную разметку.
def responses(o):
    items, sizes = check_reports(GRAPH / "answers.jsonl")
    assert len(items) == 55 and all(r["answer"] and r["stop"] == "stop" for r in items.values())
    grades = json.loads((GRAPH / "assessment.json").read_text(encoding="utf-8"))
    assert set(grades["roles"]) == {i+"/"+method for i in RUBRIC["roles"] for method in ["local", "vector"]}
    for method, true, tokens in [("local", 3, 2878), ("vector", 0, 4694)]:
        keys = [k for k in grades["roles"] if k.endswith("/"+method)]
        c, a, b, sec = costs(items, lambda k: k in keys)
        count = sum(grades["roles"][k][0] for k in keys)
        assert c == 4 and count == true and a + b == tokens
        print(method, "ключ", count, "из", c, "токенов", a+b)
    groups = [set(t) for t in RUBRIC["events"].values()]
    assert all(key in items for name in ["roles", "events", "letters", "chain_examples"] for key in grades[name])
    for key, (events, explanation) in grades["events"].items():
        assert len(set(events)) == len(events) and set(events) <= o.events and explanation
        found = sum(bool(group.intersection(events)) for group in groups)
        score = len(events), found
        print(key, "события и линии", score)
        assert score == {"overview/vector": (0, 0), "reduce/overview/1": (8, 4),
                         "reduce/overview/2": (6, 3)}[key]
    assert not any(item[0] for item in grades["letters"].values())
    for k in ["1", "2"]:
        assert sizes["reduce/overview/"+k] == (12 if k == "1" else 21)
    assert costs(items, lambda t: t.startswith("report/"))[:3] == (11, 11304, 3299)
    assert costs(items, lambda t: "overview/1" in t)[:3] == (5, 2766, 1094)
    assert costs(items, lambda t: "overview/2" in t)[:3] == (8, 4384, 1278)
    assert costs(items, lambda t: "overview/vector" == t)[:3] == (1, 1678, 186)
    assert len(items["reduce/overview/1"]["answer"].split()) == 167
    from graph_audit import cited, report_links, data
    parts, _ = data()
    seen, wrong = report_links(parts, items, "1", "overview")
    assert len(seen) == 11 and seen == wrong and set(seen) == {"100", "80", "9", "8"}
    assert report_links(parts, items, "2", "overview") == ([], [])
    assert not cited(items["z/local"]["answer"], parts["z/local"])[1]
    print("Обзор по четырём сводкам. Ошибки адресации", len(wrong), "из", len(seen))
    assert len(grades["chain_examples"]["l/walk"][0]) == 3
    assert "секундант" not in items["z/local"]["answer"].lower() and "[F4]" in items["z/local"]["answer"]
    # Таблица сопряжённости в материалах курса, без выдачи для отдельных решений судьи.
    truth, n, said_yes, false_pos = 22, 96, 50, 31
    true_pos = said_yes - false_pos
    false_neg = truth - true_pos
    true_neg = (n-truth) - false_pos
    assert (true_pos, false_pos, false_neg, true_neg) == (19, 31, 3, 43)
    assert true_pos + true_neg == 62 < n - truth == 74


def kin():
    from kinship import FILE, valid, audit
    d = json.loads(FILE.read_text(encoding="utf-8"))
    assert len(d) == 40
    assert audit(d) == {"sibling": 17, "elder": 23, "Several": 14, "Wrong": 32}
    unique = {(r["case"][1], r["case"][3]): r for r in d}
    assert len(unique) == 36
    assert audit(unique.values()) == {"sibling": 13, "elder": 23, "Several": 10, "Wrong": 29}
    example, = [r for r in d if r["case"][1] == "Драко_Малфой"]
    assert valid(example) == {"Люциус_Малфой"}
    assert {x for a, x, b in example["paths"]} == {"Люциус_Малфой", "Слизерин", "Малфои"}
    print("Пути через родителя", len(d), "несколько родителей", 14, "есть другие пути", 32)

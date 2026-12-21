"""Раздельное кодирование, пропуски строк, InfoNCE и точные соседи."""
from collections import Counter
from math import exp, log, sqrt
from statistics import mean

from retrieval import Index, ids, load, ndcg
from vectors import corpus, dense, dense_scores, dot, fragment_rank, matrix, measures, rank, unit

METHODS = ["bgem3", "minilm", "scirus"]


def softmax(values, tau):
    if tau <= 0 or not values:
        raise ValueError("Нужно указать кандидатов и положительную температуру")
    largest = max(values)
    weights = [exp((x - largest) / tau) for x in values]
    norm = sum(weights)
    return [w / norm for w in weights]


def derivative_check(scores, tau):
    """Положительная строка идёт первой. Проверяем знак и величину всех производных."""
    p = softmax(scores, tau)
    derivative = [(x - (j == 0)) / tau for j, x in enumerate(p)]
    h = 1e-6
    for j, target in enumerate(derivative):
        plus, minus = list(scores), list(scores)
        plus[j] += h
        minus[j] -= h
        estimate = (log(softmax(minus, tau)[0]) - log(softmax(plus, tau)[0])) / (2 * h)
        assert abs(estimate - target) < 1e-6
    # При общем сдвиге всех оценок отношение не меняется.
    assert abs(sum(derivative)) < 1e-10
    return derivative


def slices(lines, complete=False):
    """Четыре строки с шагом две. Для полной версии добавляем пропущенный конец."""
    n = len(lines)
    if not n:
        return []
    starts = list(range(0, max(1, n - 3), 2))
    if complete and starts[-1] + 4 < n:
        starts.append(n - 4)
    return [lines[j:j + 4] for j in starts]


def compare(name):
    docs, questions, fields = load(name)
    idx = Index(docs, fields)
    words = {i: ids(idx.search(query)) for i, (query, _) in questions.items()}
    results = {"bm25f": words}
    results.update((m, dense(name, m)) for m in METHODS)
    out = {k: measures(r, questions) for k, r in results.items()}
    print(name, "    P@5 R@10 MRR@10 nDCG@10")
    for k, values in out.items():
        print(f"{k:10}", *(f"{v:.3f}" for v in values))
    return tuple(vals[-1] for vals in out.values())


def check_chunks(docs, qs):
    stanzas = [[s.strip() for s in d["текст"].split(" / ") if s.strip()] for d in docs.values()]
    cuts = [slices(x) for x in stanzas]
    assert sum(map(len, cuts)) == 2275
    skipped = sum(len(x) > 4 and len(x) % 2 for x in stanzas)
    assert skipped == 12 and sum(len(slices(x, True)) for x in stanzas) == 2287
    assert slices([]) == [] and slices([1, 2]) == [[1, 2]]
    assert slices([1, 2, 3, 4, 5])[-1][-1] == 4
    for n in range(1, 800):
        assert {j for group in slices(list(range(n)), True) for j in group} == set(range(n))
    owners = [o[0] for o in matrix("onegin", "windows-owner.npy")]
    assert owners[:2275] == [i for i, parts in enumerate(cuts) for _ in parts]
    assert owners[2275:] == [i for i, x in enumerate(stanzas) if len(x) > 4 and len(x) % 2]
    for model, expected in [("minilm", (.451, .534, .323, .534, .325)),
                            ("bgem3", (.686, .7, .451, .7, .442))]:
        setups = [("halves", max, True), ("windows", max, False), ("windows", mean, False),
                  ("windows", max, True), ("windows", mean, True)]
        gains = tuple(measures(fragment_rank(model, *s), qs)[-1] for s in setups)
        print(model, "половины, окна, окна с покрытием", gains)
        assert gains == expected


def compression(qs):
    documents, questions = corpus()
    def signs(row):
        return tuple(1 if x >= 0 else -1 for x in row)

    sign_docs = {k: signs(v) for k, v in documents.items()}
    small = {k: unit(v[:256]) for k, v in documents.items()}
    exact = dense_scores()
    asymmetric, binary, short, refined = {}, {}, {}, {}
    for q, vec in questions.items():
        asymmetric[q] = rank({k: dot(v, vec) for k, v in sign_docs.items()})
        bits = signs(vec)
        binary[q] = rank({k: dot(v, bits) for k, v in sign_docs.items()})
        short[q] = rank({k: dot(v, vec[:256]) for k, v in small.items()})
        refined[q] = rank({k: exact[q][k] for k in binary[q][:50]})
    values = [measures(r, qs)[-1] for r in [asymmetric, binary, short, refined]]
    print("Знаки в базе, с обеих сторон, усечение, уточнение", values)
    assert values == [.644, .578, .566, .65]  # Устойчивая сортировка.


def check_prefix():
    """Для E5 не меняем ни документы, ни разметку, ни способ упорядочения."""
    expected = {"review": (.898, .904), "geometry": (.795, .770),
                "onegin": (.573, .596), "credit": (.930, .893)}
    for name, target in expected.items():
        docs, questions = corpus(name, "e5")
        plain = matrix(name, f"{name}-e5-plain.npy")
        assert len(plain) == len(questions)
        assert all(abs(dot(v, v) - 1) < 1e-4 for v in [*docs.values(), *questions.values(), *plain])
        original = dense(name, "e5")
        changed = {q: rank({k: dot(v, d) for k, d in docs.items()})[:10]
                   for q, v in zip(questions, plain)}
        sample = load(name)[1]
        gains = tuple(measures(scores, sample)[-1] for scores in (original, changed))
        print("E5 с префиксом и без него", name, gains)
        assert gains == target
        if name == "geometry":
            assert original["a01"][0] == "A14" and changed["a01"][0] == "A15"
        if name == "onegin":
            assert original["o05"][0] == "4.XXVIII" and changed["o05"][0] == "4.XII"


def run():
    check_prefix()
    expected = {"onegin": (.689, .649, .415, .081), "review": (.753, .916, .75, .578),
                "geometry": (.799, .854, .731, .44), "credit": (.771, .954, .819, .798)}
    for name, values in expected.items():
        assert compare(name) == values
    docs, qs, weights = load("onegin")
    ix = Index(docs, weights)
    assert ix.search("поединок") == [] and list(ix.inv["поединк"]) == ["6.XIII", "8.XII"]
    for model in METHODS:
        d, q = corpus("onegin", model)
        assert all(abs(dot(v, v) - 1) < 1e-4 for v in [*d.values(), *q.values()])
        s = dense_scores("onegin", model)
        gold = [s[i][k] for i, (_, g) in qs.items() for k in g if g[k] == 2]
        assert len(gold) == 19 and max(gold) < .7
        if model == "bgem3":
            a, b = d["6.XXX"], q["o11"]
            assert abs(sum((x - y) ** 2 for x, y in zip(a, b)) - (2 - 2 * dot(a, b))) < 1e-5
            assert rank(s["o02"])[42] == "8.XLVII"
            assert round(min(gold), 3) == .348 and round(max(gold), 3) == .634
            other = [v for i, row in s.items() for k, v in row.items() if qs[i][1].get(k) != 2]
            assert round(mean(v > min(gold) for v in other), 3) == .599
    for tau, expected in [(1., .178), (.1, .215), (.05, .171)]:
        scores = dense_scores()["o11"]
        candidates = ["6.XXX", "6.IX", "2.XV", "4.XXV", "5.II", "1.I"]
        row = [scores[i] for i in candidates]
        p = softmax(row, tau)
        derivatives = derivative_check(row, tau)
        if tau == .05:
            assert [round(x / tau, 2) for x in row[:3]] == [9.97, 11., 10.63]
            assert [round(v, 2) for v in derivatives[:3]] == [-16.58, 9.56, 6.63]
            assert round(sum(p[3:]), 3) == .019 and round(-log(p[0]), 3) == 1.766
            lower = derivative_check(row, .01)
            assert lower[1] > derivatives[1] and lower[3] < derivatives[3]
            print("Производные для первых трёх строк", [round(v, 2) for v in derivatives[:3]])
        assert round(p[0], 3) == expected and abs(sum(p) - 1.) < 1e-10
        print("τ", tau, "вероятности", [round(v, 3) for v in p], "потеря", round(-log(p[0]), 3))
    assert qs["o11"][1]["6.XXVI"] == 1
    assert softmax([1., 1., 1.], .001) == [1/3] * 3
    assert dense("review")["q05"][:2] == ["R66", "R91"]
    assert dense("review")["q15"][:2] == ["R65", "R61"]
    a02 = dense("geometry")["a02"]
    assert a02[0] == "A29" and a02[6] == "A14"
    assert round(ndcg(a02, load("geometry")[1]["a02"][1], 10), 3) == .389
    check_chunks(docs, qs)
    compression(qs)
    try:
        unit([0., 0.])
    except ValueError:
        pass
    else:
        raise AssertionError("Нулевая норма")

"""Слияние трёх выдач. Один вопрос, затем оценка по всей выборке."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
import json
import math
from statistics import fmean

from retrieval import DATA, ids, load, ndcg, read_csv


ROOT = DATA / "hybrid"
MAIN = ("BM25F", "BGE-M3", "граф")
DATASETS = ("onegin", "qa", "reg")
METHODS = ("rrf", "minmax", "z", "dbsf", "mnz")
GRID = (0, .5, 1, 2)
CONSTANTS = (0, 1, 2, 5, 10, 20, 40, 60, 100, 200, 1000)


def read(file):
    return json.loads((ROOT / file).read_text(encoding="utf-8"))


def qa_rows():
    return {r["id"]: r for r in read_csv(ROOT / "qa_onegin.csv")}


@lru_cache(maxsize=3)
def dataset(name):
    if name not in DATASETS:
        raise ValueError(name)
    docs, questions, _ = load("review" if name == "reg" else "onegin")
    if name == "qa":
        questions = {key: (r["вопрос"], dict.fromkeys(r["строфы"].split(";"), 1))
                     for key, r in qa_rows().items()}
    texts = {d: r["текст"].replace(" / ", "\n") if "текст" in r
             else r["название"] + ". " + r["формулировка"] for d, r in docs.items()}
    runs = read("runs_"+name+".json")
    for channel, by_question in runs.items():
        if set(by_question) != set(questions):
            raise ValueError("Наборы вопросов различаются")
        for q, ranked in by_question.items():
            if (len(set(ids(ranked))) != len(ranked) or not set(ids(ranked)) <= texts.keys()
                    or not questions[q][1].keys() <= texts.keys() or len(ranked) > 100):
                raise ValueError(f"Проверьте список документов для {channel}, {q}")
    return texts, questions, runs


def channels(runs, qid, names=MAIN):
    return {c: runs[c][qid] for c in names if c in runs}


def gains(ranked, method, k=60):
    if method not in METHODS or k < 0:
        raise ValueError("Ожидаются известный способ и неотрицательная константа")
    if method == "rrf":
        return [1/(k+j) for j in range(1, len(ranked)+1)]
    if not ranked:
        return []
    scores = [v for d, v in ranked]
    low, high = min(scores), max(scores)
    if high == low:
        return [0. if method == "z" else 1.] * len(scores)
    if method in ("minmax", "mnz"):
        return [(s-low)/(high-low) for s in scores]
    avg = fmean(scores)
    sd = math.sqrt(fmean((s-avg)**2 for s in scores))
    z = [(s-avg)/sd for s in scores]
    if method == "z":
        return z
    return [min(1., max(0., .5+v/6)) for v in z]


def merge(lists, method="rrf", *, k=60, weights=None, depth=100, by_rank=None):
    """Оценивает только предъявленные документы, пропуск даёт ноль.
    При равенстве — лучшее место, затем адрес для RRF и minmax (fusion8).
    Для протокола extra8 при равенстве оценок оставьте by_rank=False.
    """
    if by_rank is None:
        by_rank = method in ("rrf", "minmax")
    if depth < 1:
        raise ValueError("Глубина должна быть положительной")
    if weights is None:
        weights = dict.fromkeys(lists, 1.)
    if (weights.keys() != lists.keys() or not any(weights.values())
            or any(w < 0 or not math.isfinite(w) for w in weights.values())):
        raise ValueError("Ожидаются веса всех каналов, хотя бы один строго положительный")
    scores, best, count = defaultdict(float), {}, Counter()
    for name, listing in lists.items():
        ranked = listing[:depth]
        w = weights[name]
        if not w:
            continue
        if (len(set(ids(ranked))) != len(ranked)
                or any(not math.isfinite(s) for d, s in ranked)):
            raise ValueError(f"Повтор или недопустимая оценка в канале {name}")
        for r, ((d, _), v) in enumerate(zip(ranked, gains(ranked, method, k)), 1):
            scores[d] += w/(k+r) if method == "rrf" else w*v
            count[d] += 1
            best[d] = min(r, best.get(d, r)) if by_rank else 0
    if method == "mnz":
        scores = {d: value*count[d] for d, value in scores.items()}
    return sorted(scores.items(), key=lambda x: (-x[1], best[x[0]], x[0]))


def pools(runs, q):
    result = {"BGE-M3": ids(runs["BGE-M3"][q])[:20]}
    for n in range(2, 1+len(channels(runs, q))):
        group = channels(runs, q, MAIN[:n])
        result["RRF "+" + ".join(group)] = ids(merge(group))[:20]
    return result


def position(docs, grades):
    return next((i for i, d in enumerate(docs, 1) if grades.get(d, 0) > 0), None)


def measure(docs, grades, limit=10):
    relevant = {d for d, v in grades.items() if v > 0}
    if not relevant or len(docs) != len(set(docs)):
        raise ValueError("Нужна непустая разметка и список без повторов")
    hits = len(set(docs[:limit]) & relevant)
    return ndcg(docs, grades, 10), hits/len(relevant)


def report(questions, ranks, limit=10):
    values = [measure(ranks[q], g, limit) for q, (_, g) in questions.items()]
    return tuple(round(fmean(v), 3) for v in zip(*values))


def selection(questions, runs, method="rrf", constants=(60,), digits=None):
    """Полный перебор. Для каждого исключения целевой балл берётся только после выбора.
    digits=3 воспроизводит округление в материалах занятия до усреднения.
    При равенстве победит первый набор в порядке констант и произведения сеток.
    """
    if len(questions) < 2 or not constants:
        raise ValueError("Нужно от двух вопросов и список констант")
    names = [c for c in MAIN if c in runs]
    tests = {}
    for k in constants:
        for weights in product(GRID, repeat=len(names)):
            if not any(weights):
                continue
            w = dict(zip(names, weights))
            values = {}
            for q, (text, grades) in questions.items():
                ranking = ids(merge(channels(runs, q), method, weights=w, k=k))
                value = measure(ranking, grades)
                values[q] = value if digits is None else (round(value[0], digits), value[1])
            tests[(k, weights)] = values

    def train(excluded):
        return max(tests, key=lambda key: math.fsum(x[0] for q, x in tests[key].items() if q != excluded))

    chosen = train(None)
    choices = {q: train(q) for q in questions}
    unseen = {q: tests[key][q] for q, key in choices.items()}
    return {"all": chosen, "resubstitution": fmean(v[0] for v in tests[chosen].values()),
            "held": choices, "test": tuple(fmean(col) for col in zip(*unseen.values())), "scores": unseen}


def chorus(questions, runs):
    counts, hits, exclusive = Counter(), Counter(), Counter()
    tops = 0
    for q, (_, grades) in questions.items():
        returned = defaultdict(list)
        for name, ranking in channels(runs, q).items():
            for d in ids(ranking[:10]):
                returned[d].append(name)
            if name in MAIN[:2] and ranking:
                tops += grades.get(ranking[0][0], 0) > 0
        for d, names in returned.items():
            n = len(names)
            counts[n] += 1
            if grades.get(d, 0) > 0:
                hits[n] += 1
                if n == 1:
                    exclusive[names[0]] += 1
    return {n: (hits[n], counts[n]) for n in sorted(counts)}, dict(exclusive), tops


if __name__ == "__main__":
    for name in DATASETS:
        _, sample, engine = dataset(name)
        print(name, chorus(sample, engine))
        for c in engine:
            result = {q: ids(engine[c][q]) for q in sample}
            print(c, report(sample, result))
        for method in METHODS:
            ranks = {q: ids(merge(channels(engine, q), method, by_rank=method == "rrf")) for q in sample}
            print(method, report(sample, ranks))
        for method, ks, digits in [("rrf", (60,), 3), ("rrf", CONSTANTS, None), ("minmax", (60,), None)]:
            result = selection(sample, engine, method, ks, digits)
            print(method, len(ks), result["all"], round(result["resubstitution"], 3),
                  tuple(round(x, 3) for x in result["test"]), Counter(result["held"].values()))

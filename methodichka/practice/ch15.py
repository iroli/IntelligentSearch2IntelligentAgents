"""Итоговый практикум. От номера фрагмента к ответу и журналу проверки."""
from collections import Counter, defaultdict
import csv
import json
from math import fsum, log2, isclose
from random import Random
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent / "data/hp"
CHANNELS = ("words", "tfidf", "vector", "graph", "ppr", "hybrid", "rerank")
FUSE = ("words", "graph", "vector")
SETTINGS = ((60, 50), (10, 50), (60, 20))


def merge(ranks, k, depth):
    if depth > 50 or depth < 1 or k < 0:
        raise ValueError("У каждого канала сохранено не более 50 мест")
    score, best = defaultdict(float), {}
    for c in FUSE:
        for i, doc in enumerate(ranks[c][:depth], 1):
            score[doc] += 1 / (k+i)
            best[doc] = min(i, best.get(doc, i))
    return sorted(score, key=lambda d: (-score[d], best[d], d))[:10]


def rows(n):
    data = [json.loads(x) for x in (ROOT / f"rank{n}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(data) == n
    for i, r in enumerate(data):
        assert r["id"] == f"q{i:03d}" and r["gold"]
        assert len(set(r["gold"])) == len(r["gold"])
        assert set(r["ranked"]) == set(CHANNELS)
        for c, values in r["ranked"].items():
            assert len(values) == len(set(values)) <= (50 if c in FUSE else 10)
            assert all(0 <= v < 5926 for v in values + r["gold"])
        assert merge(r["ranked"], *SETTINGS[0]) == r["ranked"]["hybrid"]
    return data


def metrics(ranked, gold):
    relevant = set(gold)
    if not relevant or len(set(ranked)) != len(ranked):
        raise ValueError("Ожидаются эталон и список без повторов")
    hits = [i for i, d in enumerate(ranked[:10], 1) if d in relevant]
    n = sum(i <= 5 for i in hits)
    discount = lambda items: fsum(1 / log2(i+1) for i in items)
    return dict(P5=n/5, H5=int(n > 0), H10=int(bool(hits)), R5=n/len(relevant),
                R10=len(hits)/len(relevant), RR=1/hits[0] if hits else 0,
                nDCG=discount(hits)/discount(range(1, min(len(relevant), 10)+1)))


def collect(records, retrieve):
    result = [metrics(retrieve(row), row["gold"]) for row in records]
    return {name: fmean(r[name] for r in result) for name in result[0]}


def channels(data):
    print("Семь списков. Вопросов", len(data))
    for name in CHANNELS:
        result = collect(data, lambda row: row["ranked"][name])
        print(f"{name:9}", " ".join(f"{k} {v:.3f}" for k, v in result.items()))
        yield result


def paired(data):
    baseline = []
    for k, depth in SETTINGS:
        pairs = [(q, metrics(merge(q["ranked"], k, depth), q["gold"])) for q in data]
        if not baseline:
            baseline = pairs
        wins = [r["id"] for (r, v), (_, b) in zip(pairs, baseline) if v["H5"] > b["H5"]]
        lost = [r["id"] for (r, v), (_, b) in zip(pairs, baseline) if v["H5"] < b["H5"]]
        hits = sum(v["H5"] for _, v in pairs)
        score = fmean(v["nDCG"] for _, v in pairs)
        print(f"k={k}, D={depth}, {hits}/{len(data)} = {hits/len(data):.3f}, nDCG@10 {score:.3f}",
              "добавились", wins, "ушли", lost)
        yield hits, round(score, 3), wins, lost


def f1(expected, actual):
    if not expected or not actual:
        return 0.0
    intersection = sum((Counter(expected) & Counter(actual)).values())
    return 2*intersection/(len(expected)+len(actual))


def answers(data):
    assert sum(r["in_text"] for r in data) == 136 and sum(r["routed"] for r in data) == 165
    for mode in ["text", "graph"]:
        exact, original, scores = [], [], []
        for r in data:
            a, g = r[mode], r["expected"]
            exact.append(set(a) == set(g))
            if mode == "graph" and r["template"] == "организация":
                original.append(set(g) <= set(a))
            else:
                original.append(exact[-1])
            scores.append(f1(g, a))
        values = sum(exact), sum(original), round(fmean(scores), 3)
        assert values == {"text": (84, 84, .569), "graph": (124, 146, .861)}[mode]
        print(mode, "равенство, оценка образца, средняя F1", *values)
    parents = [r for r in data if r["template"] == "родители"]
    assert sum(metrics(q["ranked"]["hybrid"], q["gold"])["H5"] for q in parents) == 28
    assert not any(set(r["expected"]) == set(r["text"]) for r in parents)
    assert sum(set(r["expected"]) == set(r["graph"]) for r in parents) == len(parents) == 30
    sample = list(data)
    Random(4).shuffle(sample)
    judge = [(set(x["expected"]), set(x[k])) for x in sample[:12] for k in ("text", "graph")]
    assert sum(g <= a and bool(a) for g, a in judge) == 16
    assert sum(g == a for g, a in judge) == 15
    assert sum((g == a) != (g <= a and bool(a)) for g, a in judge) == 1
    assert f1([3, 3, 5], [3, 5]) == .8  # при равных множествах повторы влияют на F1


def goose(log=ROOT/"goose", prefix="ollama"):
    for i in (range(1, 7) if prefix == "ollama" else range(1, 3)):
        file = log / f"goose_{prefix}_{i}.json"
        row = json.loads(file.read_text(encoding="utf-8"))
        displayed = file.with_suffix(".txt").read_text(encoding="utf-8")
        assert row["provider"] == prefix and row["code"] == 0
        tools = [t for t in row["methods"] if t["method"] == "tools/list"]
        assert len(tools) == 2 and {len(t["tools"]) for t in tools} == {3, 7}
        state = set()
        flags = []
        calls = [t for t in row["methods"] if t["method"] == "tools/call"]
        for call in calls:
            assert call["tool"] in displayed
            fact = call["received"]
            if call["tool"] == "verify_answer" and not call["isError"]:
                assert call["args"]["trace"] == fact["trace"] and fact["trace"] in state
                flags.append(fact["итог"])
            elif fact.get("trace") and not call["isError"]:
                state.add(fact["trace"])
        yield [t["tool"] for t in calls], flags, displayed


def evidence():
    # Один разобранный набор для каждого ответа. У вопроса q174 он состоит из двух фрагментов.
    with (ROOT / "evidence.tsv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def check_sources(records):
    expected = defaultdict(set)
    for row in evidence():
        i = int(row["номер"])
        assert 0 <= i < 5926 and i not in expected[row["вопрос"]]
        assert row["основание"] and int(row["правка"]) > 0 and len(row["sha256_текста"]) == 64
        expected[row["вопрос"]].add(i)
    assert set(expected) == {r["id"] for r in records}
    assert len(expected["q174"]) == 2 and sum(map(len, expected.values())) == 15
    proxy, complete = [], []
    for name in CHANNELS:
        hits = 0
        missing = []
        for r in records:
            first = set(r["ranked"][name][:5])
            hits += bool(first & set(r["gold"]))
            if not expected[r["id"]] <= first:
                missing.append(r["id"])
        proxy.append(hits)
        complete.append(len(records) - len(missing))
        print(name, "по основам", hits, "все выбранные фрагменты", complete[-1], "пропуски", missing)
        if name == "hybrid":
            assert missing == ["q174"]
    assert proxy == [14, 14, 14, 14, 1, 14, 14]
    assert complete == [8, 9, 12, 12, 1, 13, 12]


def count_pair():
    with (ROOT / "pair.tsv").open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f, delimiter="\t"))
    assert len(data) == len({r["chapter"] for r in data}) == 199
    assert all(int(r["revision"]) and {r["harry"], r["dobby"]} <= {"0", "1", "2"} for r in data)
    cast = {r["chapter"] for r in data if r["harry"] == r["dobby"] == "2"}
    named = {r["chapter"] for r in data if "0" not in (r["harry"], r["dobby"])}
    assert len(cast) == 14 and len(named) == 37
    assert "Глава_2_03" in named-cast
    print("Действуют оба", len(cast), "с простыми упоминаниями", len(named))


def run():
    count_pair()
    demo = metrics([0, 1, 2, 3, 4], [3, 7, 8, 9])
    assert (demo["P5"], demo["H5"], demo["R5"], demo["RR"]) == (.2, 1, .25, .25)
    for args in (([1, 1], [1]), ([3], [])):
        try:
            metrics(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("Ошибочная разметка принята")
    base, new = rows(170), rows(184)
    assert len({r["query"] for r in base}) == 159 and len({r["query"] for r in new}) == 173
    assert sum(len(r["gold"]) > 1 for r in base) == 74
    for a, b in zip(base, new):
        assert all(a[k] == b[k] for k in ("id", "gold", "query", "template"))
        assert all(a["ranked"][k] == b["ranked"][k] for k in CHANNELS if k != "ppr")
    assert sum(a["ranked"]["ppr"] != b["ranked"]["ppr"] for a, b in zip(base, new)) == 4
    before, after = list(channels(base)), list(channels(new))
    assert [round(r["H5"]*170) for r in before] == [115, 115, 132, 116, 79, 127, 129]
    assert [round(r["H10"]*170) for r in before] == [124, 126, 135, 123, 93, 136, 140]
    assert [round(r["R5"], 3) for r in before] == [.561, .549, .676, .609, .399, .646, .650]
    assert [round(r["H5"]*184) for r in after] == [129, 129, 146, 130, 80, 141, 143]
    assert all(r["template"] == "предмет" for r in new[170:])
    check_sources(new[170:])
    assert isclose(collect(new[170:], lambda r: r["ranked"]["hybrid"])["RR"], 13/14)
    better = ["q028", "q152", "q158", "q164"]
    assert list(paired(new)) == [(141, .640, [], []), (144, .653, better, ["q102"]),
                                 (143, .650, better, ["q102", "q106"])]
    answers(base)
    live = list(goose())
    assert [k for _, k, _ in live] == [[], [], ["отклонён"], [], ["принят"], []]
    assert "В данных ответа нет." in live[-1][2]
    assert "output-token limit" in live[3][2]
    assert [k for _, k, _ in goose(ROOT/"plan", "plan")] == [["принят"], ["отказ"]]
    print("Локальная модель. Проверок в шести сессиях", sum(len(k) for _, k, _ in live))

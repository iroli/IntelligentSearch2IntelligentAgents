"""Сравнение TransE и DistMult на отложенных тройках, без стороннего сервиса."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import mean

import torch
from graph_search import Onegin


def value(h, r, t, kind):
    if kind == "TransE":
        return -torch.linalg.vector_norm(h + r - t, ord=1, dim=-1)
    if kind == "DistMult":
        # Сначала перемножаем h и t, чтобы равенство было и численно точным.
        return (h*t*r).sum(dim=-1)
    raise ValueError(kind)


def train(triples, n, relations, kind, seed, epochs=240):
    # Отрицательные примеры не содержат ни одной обучающей тройки.
    # Проверочные тройки при их подборе неизвестны.
    bad = []
    known = set(triples)
    for s, p, o in triples:
        possible = [(i, p, o) for i in range(n)] + [(s, p, i) for i in range(n)]
        bad.append([item for item in possible if item not in known])
    rng = Random(seed)
    torch.manual_seed(seed)
    e = torch.empty((n, 16), requires_grad=True)
    r = torch.empty((relations, 16), requires_grad=True)
    torch.nn.init.xavier_uniform_(e)
    torch.nn.init.xavier_uniform_(r)
    optimizer = torch.optim.Adam([e, r], lr=.03)
    a, b, c = torch.tensor(triples).T
    for _ in range(epochs):
        i, j, k = torch.tensor([rng.choice(group) for group in bad]).T
        pos = value(e[a], r[b], e[c], kind)
        neg = value(e[i], r[j], e[k], kind)
        loss = torch.relu(1. + neg - pos).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            e.copy_(torch.nn.functional.normalize(e))
    return e.detach(), r.detach()


def rank_of(scores, i):
    # Среднее место при точном равенстве, без исключения остальных правильных ответов.
    return .5 + int((scores > scores[i]).sum()) + int((scores == scores[i]).sum())/2


def execute():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    graph = Onegin()
    people = {p: i for i, p in enumerate(sorted(graph.nodes))}
    relations = {p: i for i, p in enumerate(sorted({p for _, p, _ in graph.facts}))}

    def ids(triple):
        a, b, c = triple
        return people[a], relations[b], people[c]

    facts = [ids(t) for t in sorted(graph.facts)]
    query = ids(("объяснение_в_саду", "ответНа", "письмо_Татьяны"))
    sister = ids(("Ольга", "сестра", "Татьяна"))
    friend = ids(("Онегин", "друг", "Ленский"))
    held = sorted(Random(42).sample(sorted(facts), 13))
    # Этот срез одинаков для всех пяти запусков и обеих моделей.
    training = [row for row in facts if row not in held]
    assert len(training) == 74 and not set(training).intersection(held)
    freq = Counter(t for h, p, t in training)
    scores = torch.tensor([freq[i] for i in range(len(people))])
    result = {"held": [item for item in sorted(graph.facts) if ids(item) in held],
              "частота": [rank_of(scores, c) for _, _, c in held]}
    for kind in ["TransE", "DistMult"]:
        result[kind] = []
        for seed in range(5):
            # Три разных упражнения с разными обучающими множествами.
            def fit(rows):
                return train(rows, len(people), len(relations), kind, seed)

            e, r = fit(training)
            ranks = [rank_of(value(e[a], r[b], e, kind), c) for a, b, c in held]
            e, r = fit(facts)
            a, b, c = query
            delta = float(value(e[a], r[b], e[c], kind) - value(e[c], r[b], e[a], kind))
            if kind == "DistMult":
                assert delta == 0
            separate = []
            for check in [sister, friend]:
                a, b, c = check
                subset = [row for row in facts if row != check]
                assert len(subset) == 86 and (c, b, a) in subset
                e, r = fit(subset)
                separate.append(rank_of(value(e[a], r[b], e, kind), c))
            result[kind].append(dict(seed=seed, ranks=ranks, direct=round(delta, 6),
                                     sister=separate[0], friend=separate[1]))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="сохранить новые результаты в свободный файл")
    args = parser.parse_args()
    data = execute()
    for name in ("частота", "TransE", "DistMult"):
        ranks = data[name] if name == "частота" else [v for r in data[name] for v in r["ranks"]]
        print(name, "MRR", round(mean(1/r for r in ranks), 4), "Hits@3", round(mean(r <= 3 for r in ranks), 4))
        if name != "частота":
            for key in ("direct", "sister", "friend"):
                print(key, [r[key] for r in data[name]])
    if args.write:
        with args.write.open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()

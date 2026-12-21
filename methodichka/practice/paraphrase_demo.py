"""Пары ParaPhraser. Проверка меток и поиск почти одинаковых формулировок."""
import json
import re
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np


def pairs(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def split(pos, scores):
    """Подбираем порог на наблюдаемых значениях. Результат описывает только этот набор."""
    y = np.array([int(p["class"]) for p in pos])
    for g in [1, 0, -1]:
        s = scores[y == g]
        print("группа", g, len(s), "средний косинус", round(float(s.mean()), 5))
    use = y != 0
    x, target = scores[use], y[use] == 1
    hits, threshold = max((int(np.sum((x >= t) == target)), float(t)) for t in x)
    print("На крайних группах", hits, "из", len(x), "порог", round(threshold, 5),
          "доля", round(hits / len(x), 5))
    print("На сетке с шагом 0,01", max((np.mean((x >= t / 100) == target), t / 100)
                                      for t in range(101)))


def bert(test, model):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    net = AutoModel.from_pretrained(str(model), local_files_only=True, use_safetensors=True)
    net.eval()
    names = list(dict.fromkeys(p[z] for p in test for z in ("text_1", "text_2")))
    print("Уникальных заголовков", len(names))
    values = []
    with torch.inference_mode():
        for k in range(0, len(names), 32):
            inputs = tok(names[k:k + 32], padding=True, truncation=True, return_tensors="pt")
            states = net(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            mean = (states * mask).sum(1) / mask.sum(1)
            values.extend(torch.nn.functional.normalize(mean).numpy())
    vectors = dict(zip(names, values))
    scores = np.array([vectors[r["text_1"]] @ vectors[r["text_2"]] for r in test])
    split(test, scores)


def experiment(path, lit):
    import faiss
    train = pairs(lit / "paraphraser-train.jsonl")
    test = pairs(lit / "paraphraser-test.jsonl")
    heads = json.loads((path / "headlines.json").read_text(encoding="utf-8"))
    mapping = {v: i for i, v in enumerate(heads)}
    x = np.load(path / "emb_headlines.npy", allow_pickle=False)
    assert len(heads) == len(mapping) == len(x) == 14738
    assert set(heads) == {p[k] for p in train + test for k in ["text_1", "text_2"]}
    labels = {frozenset((mapping[p["text_1"]], mapping[p["text_2"]])): p["class"]
              for p in train + test}
    print("MiniLM")
    split(test, np.array([x[mapping[p["text_1"]]] @ x[mapping[p["text_2"]]] for p in test]))
    pos = [p for p in train if p["class"] == "1"]
    a = np.array([mapping[p["text_1"]] for p in pos])
    b = np.array([mapping[p["text_2"]] for p in pos])
    sim = x[a] @ x[b].T
    np.fill_diagonal(sim, -1)
    print("Якоря, встретившие свой текст в другом столбце", np.isin(a, b).sum())
    for size in [8, 512, len(pos)]:
        rng = np.random.default_rng(0)
        fractions = []
        for _ in range(48):
            order = rng.permutation(len(a))
            count = 0
            for i in range(0, len(order), size):
                batch = order[i:i + size]
                count += (sim[np.ix_(batch, batch)].max(axis=1) >= .9).sum()
            fractions.append(count / len(order))
        print("Пакет", size, "средняя доля по 48 перестановкам", round(np.mean(fractions), 6))
    sample = [pair for pair in test if pair["class"] == "1"]
    pick = [sample[i] for i in np.random.default_rng(7).choice(len(sample), 8, replace=False)]
    u = x[[mapping[p["text_1"]] for p in pick]]
    v = x[[mapping[p["text_2"]] for p in pick]]
    logits = u @ v.T / .05
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    print("Правильный столбец", int((prob.argmax(axis=1) == np.arange(8)).sum()), "из 8")
    print("Средняя потеря", float(-np.log(prob.diagonal()).mean()))

    faiss.omp_set_num_threads(1)
    index = faiss.IndexHNSWFlat(x.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efSearch = 64
    index.add(x)
    val, ind = index.search(x, 2)
    near = {frozenset((i, int(j))) for i, (v, ids) in enumerate(zip(val, ind))
            for s, j in zip(v, ids) if i != j and j >= 0 and s >= .9}
    norm = [re.sub(r"\W+", "", s.lower()) for s in heads]
    same = {key for key in near if len({norm[i] for i in key}) == 1}
    print("Пары", len(near), "совпали после обработки", len(same),
          "остальные", Counter(labels.get(key) for key in near - same))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--course", type=Path, help="распакованный архив курса")
    parser.add_argument("--lit", type=Path, default=Path(__file__).resolve().parents[2] / "lit")
    parser.add_argument("--bert", type=Path, help="каталог локальной модели mBERT")
    args = parser.parse_args()
    if not args.course and not args.bert:
        parser.error("укажите --course или --bert")
    if args.course:
        experiment(args.course / "lecture_6/data", args.lit / "materials")
    if args.bert:
        bert(pairs(args.lit / "materials/paraphraser-test.jsonl"), args.bert)


if __name__ == "__main__":
    main()

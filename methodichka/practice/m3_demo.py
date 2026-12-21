"""Три представления BGE-M3. Нужны локальные файлы модели и два опубликованных слоя."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from fusion import DATASETS, ROOT, dataset, pools, read, report
from vectors import corpus

LAYERS = {
    "colbert_linear.pt": "19bfbae397c2b7524158c919d0e9b19393c5639d098f0a66932c91ed8f5f9abb",
    "sparse_linear.pt": "45c93804d2142b8f6d7ec6914ae23a1eee9c6a1d27d83d908a20d2afb3595ad9"
}


def layer(folder, file, channels):
    path = folder/file
    if hashlib.sha256(path.read_bytes()).hexdigest() != LAYERS[file]:
        raise ValueError(f"Нужна указанная в руководстве версия {file}")
    params = torch.load(path, weights_only=True, map_location="cpu")
    result = torch.nn.Linear(1024, channels)
    result.load_state_dict(params)
    return result.eval()


class M3:
    def __init__(self, folder):
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.base = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True).eval()
        self.col = layer(folder, "colbert_linear.pt", 1024)
        self.sparse = layer(folder, "sparse_linear.pt", 1)
        self.skip = {self.tok.cls_token_id, self.tok.eos_token_id, self.tok.pad_token_id, self.tok.unk_token_id}

    @torch.inference_mode()
    def encode(self, docs):
        results = {}
        order = sorted(docs, key=lambda key: -len(docs[key]))
        for n in range(0, len(order), 8):
            names = order[n:n+8]
            inputs = self.tok([docs[key] for key in names], padding=True, return_tensors="pt")
            states = self.base(**inputs).last_hidden_state
            whole = torch.nn.functional.normalize(states[:, 0])
            words = self.sparse(states).squeeze(-1).relu()
            vectors = torch.nn.functional.normalize(self.col(states[:, 1:]), dim=-1)
            for i, key in enumerate(names):
                length = int(inputs["attention_mask"][i].sum())
                sparse = {}
                ids = inputs["input_ids"][i, :length].tolist()
                for token, x in zip(ids, words[i, :length].tolist()):
                    if token not in self.skip and x > sparse.get(token, 0):
                        sparse[token] = x
                results[key] = (whole[i].numpy().copy(), {t: round(x, 4) for t, x in sparse.items()},
                                vectors[i, :length-1].numpy().astype("float16"))
        return {d: results[d] for d in docs}


def score(q, d):
    matrix = q[2].astype("float32") @ d[2].astype("float32").T
    return (float(q[0] @ d[0]), sum(x*d[1].get(t, 0) for t, x in q[1].items()),
            float(matrix.max(axis=1).mean()))


def experiment(name, docs, query, out):
    _, questions, runs = dataset(name)
    ref = read("rerank_numbers.json")[name]["пулы"]
    # Вычислим все оценки, но на втором шаге разрешим лишь кандидатов из списка.
    all_scores = {q: {d: score(row, doc) for d, doc in docs.items()} for q, row in query.items()}
    for i, label in enumerate(["BGE-M3", "M3-слова", "M3-токены"]):
        ranked = {q: [d for d in sorted(docs, key=lambda d: -s[d][i])
                      if i != 1 or s[d][i] > 0][:100] for q, s in all_scores.items()}
        differences = sum(int(ranked[q] != [d for d, _ in runs[label][q]]) for q in questions)
        print(name, label, report(questions, ranked), "списков с перестановками", differences)
    lists = {q: pools(runs, q) for q in questions}
    for label in ref:
        for method, weights in [("M3-токены", (0., 0., 1.)), ("M3-три", (.4, .2, .4))]:
            ranked = {}
            for q in questions:
                def weighted(d):
                    return sum(v*w for v, w in zip(all_scores[q][d], weights))
                ranked[q] = sorted(lists[q][label], key=weighted, reverse=True)
            r = ref[label]["переранжирование"][method]
            print(name, label, method, report(questions, ranked, 3), "в записи", (r["NDCG@10"], r["R@3"]))
    if out is not None:
        # Для автономной проверки достаточно оценок документов, вошедших в один из трёх списков.
        out[name] = {q: {d: all_scores[q][d] for d in sorted(set().union(*choices.values()))}
                     for q, choices in lists.items()}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, help="новый файл оценок кандидатов")
    a = p.parse_args()
    if a.out and a.out.exists():
        p.error("Файл уже существует")
    torch.set_num_threads(3)
    model, cache = M3(a.folder), {}
    results = {}
    for name in DATASETS:
        docs, questions, _ = dataset(name)
        key = "review" if name == "reg" else "onegin"
        stored, vectors = corpus(key)
        if key not in cache:
            cache[key] = model.encode(docs)
            encoded = cache[key]
            size = [sum(d[0].nbytes for d in encoded.values()), 8*sum(len(d[1]) for d in encoded.values()),
                    sum(d[2].nbytes for d in encoded.values())]
            print(key, "байт", size)
            assert max(np.max(abs(v[0]-np.array(stored[k]))) for k, v in encoded.items()) < 1e-5
        query = model.encode({k: t for k, (t, _) in questions.items()})
        if name == "qa":
            vectors = dict(zip(questions, np.load(ROOT/"emb_qa_bgem3.npy", allow_pickle=False)))
        assert set(query) == set(vectors)
        assert max(np.max(abs(v[0]-np.array(vectors[k]))) for k, v in query.items()) < 1e-5
        experiment(name, cache[key], query, results)
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, allow_nan=False, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()

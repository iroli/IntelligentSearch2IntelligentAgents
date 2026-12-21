"""Кодирование своего корпуса и сверка таблицы главы 7. Весовые файлы читаются локально."""
import json
import hashlib
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
from sentence_transformers import SentenceTransformer

from ch07 import slices
from retrieval import FILES, Index, ids, load, ndcg
from vectors import corpus, matrix, measures


def encode(model, texts, size=16):
    return model.encode(texts, normalize_embeddings=True, batch_size=size,
                        show_progress_bar=False).astype("float32")


def window_test(model, key, docs, questions, queries):
    groups = [[s.strip() for s in r["текст"].split(" / ") if s.strip()] for r in docs.values()]
    for part in ["halves", "windows"]:
        pairs = []
        tail = []
        for i, ls in enumerate(groups):
            if part == "halves":
                mid = len(ls)//2
                chunks = [ls[:mid], ls[mid:]]
            else:
                chunks = slices(ls)
                repaired = slices(ls, complete=True)
                if len(repaired) > len(chunks):
                    tail.append((i, "\n".join(repaired[-1])))
            pairs.extend((i, "\n".join(chunk)) for chunk in chunks if chunk)
        start = perf_counter()
        features = encode(model, [s for i, s in pairs], 24)
        print(part, "фрагментов", len(pairs), "с", round(perf_counter() - start, 2))
        if tail:
            features = np.vstack([features, encode(model, [s for i, s in tail])])
        sim = queries @ features.T
        owner = np.array([i for i, s in pairs + tail])
        known = np.array(matrix("onegin", f"{part}-{key}.npy"))
        if not np.allclose(known, sim, atol=3e-5):
            raise ValueError("Получены другие косинусы. Сверьте версию модели и разбиение.")
        for limit in sorted({len(pairs), len(owner)}):
            for op in [np.max, np.mean]:
                scores = np.column_stack([op(sim[:, :limit][:, owner[:limit] == i], axis=1)
                                          for i in range(len(docs))])
                print(limit, op.__name__, measures(ranked(scores, docs, questions), questions))


def ranked(scores, docs, questions):
    names = list(docs)
    return {qid: [names[j] for j in np.argsort(-row, kind="stable")[:10]]
            for qid, row in zip(questions, scores)}


def compare(m, key, name, folder, out, prefix, windows, paragraphs):
    docs, questions, weights = load(name, folder)
    if name == "onegin":
        texts = [r["текст"].replace(" / ", "\n") for r in docs.values()]
    else:
        texts = [r["название"] + ". " + r["формулировка"] for r in docs.values()]
    queries = [t for t, _ in questions.values()]
    if prefix:
        texts = ["passage: " + t for t in texts]
        queries = ["query: " + q for q in queries]
    lengths = [len(m.tokenizer(t, truncation=False, verbose=False)["input_ids"]) for t in texts]
    if any(len(m.tokenizer(t, truncation=False, verbose=False)["input_ids"]) > m.max_seq_length
           for t in queries):
        raise ValueError("Сократите запрос, который превышает предел входа.")
    print(name, "медиана", np.median(lengths), "максимум", max(lengths),
          "превышен предел", sum(x > m.max_seq_length for x in lengths))
    if paragraphs:
        blocks = []
        for i, r in enumerate(docs.values()):
            for p in r["формулировка"].splitlines():
                if p.strip():
                    blocks.append((i, ("passage: " if prefix else "") + r["название"] + ". " + p))
        if len({i for i, t in blocks}) != len(docs):
            raise ValueError("Есть пустой документ")
        if any(len(m.tokenizer(t)["input_ids"]) > m.max_seq_length for i, t in blocks):
            raise ValueError("Разбейте длинный абзац на более мелкие части.")
    else:
        if max(lengths) > m.max_seq_length:
            print("Модель обрежет конец записей", *(k for k, n in zip(docs, lengths)
                                                     if n > m.max_seq_length))
        blocks = list(enumerate(texts))
    begin = perf_counter()
    d = encode(m, [text for _, text in blocks])
    print("Кодирование документов, с", round(perf_counter() - begin, 2))
    q = encode(m, queries)
    owner = np.array([i for i, s in blocks])
    if folder is None:
        d0, q0 = corpus(name, key)
        for matrix1, check in [(d, d0), (q, q0)]:
            err = np.abs(matrix1 - np.array(list(check.values()))).max()
            print("Наибольшее расхождение координат", float(err))
            if err > 3e-5:
                raise ValueError("Проверьте версию модели и состав входа")
    def rank_queries(features):
        scores = features @ d.T
        if paragraphs:
            scores = np.column_stack([scores[:, owner == i].max(axis=1) for i in range(len(docs))])
        return ranked(scores, docs, questions)

    idx = Index(docs, weights)
    methods = {method: {qid: ids(idx.search(t, method)) for qid, (t, _) in questions.items()}
               for method in ["bm25", "bm25f"]}
    methods[key] = rank_queries(q)
    if prefix:
        # Меняем только вход вопросов. Все варианты используют одну и ту же матрицу документов.
        plain = encode(m, [t for t, _ in questions.values()])
        if folder is None:
            saved = np.array(matrix(name, f"{name}-e5-plain.npy"))
            if not np.allclose(plain, saved, atol=3e-5, rtol=0):
                raise ValueError("Проверьте входы вопросов без префикса")
        methods["e5-plain"] = rank_queries(plain)
    print("P@5  R@10  MRR@10  nDCG@10")
    for label, data in methods.items():
        print(label, measures(data, questions))
    print("nDCG@10 по вопросам", *methods, "затем выдача", key)
    for qid, (_, grades) in questions.items():
        print(qid, *(f"{ndcg(r[qid], grades, 10):.3f}" for r in methods.values()), *methods[key][qid])
    if out:
        out.mkdir(exist_ok=True, parents=True)
        path = out / f"{name}-{key}.npy"
        np.save(path, d)
        np.save(out / f"{name}-{key}-q.npy", q)
        if prefix:
            np.save(out / f"{name}-e5-plain.npy", plain)
        report = dict(model=key, width=int(q.shape[1]), max_tokens=m.max_seq_length,
                      length=lengths, prefix=prefix, paragraphs=paragraphs,
                      documents=list(docs), owner=owner.tolist(), questions=list(questions),
                      input_sha256=hashlib.sha256(json.dumps([texts, queries], ensure_ascii=False)
                                                  .encode("utf-8")).hexdigest(), results=methods)
        path.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if name == "onegin" and windows:
        window_test(m, key, docs, questions, q)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("key", choices=["minilm", "scirus", "bgem3", "e5", "custom"])
    p.add_argument("model", type=Path, help="каталог локальной модели Sentence Transformers")
    p.add_argument("--kg", type=Path, help="папка собственного корпуса kg")
    p.add_argument("--out", type=Path, help="отдельный каталог для результатов")
    p.add_argument("--corpus", choices=FILES, help="один учебный корпус вместо всех четырёх")
    p.add_argument("--windows", action="store_true", help="повторное кодирование окон романа")
    p.add_argument("--paragraphs", action="store_true", help="для своего корпуса, максимум по абзацам")
    a = p.parse_args()
    if not a.model.is_dir():
        p.error("укажите локальный каталог модели")
    if a.kg and (a.corpus or a.windows):
        p.error("выберите один опыт — свой корпус или сверку данных пособия")
    if not a.kg and (a.paragraphs or a.key == "custom"):
        p.error("укажите свою папку --kg")
    if a.windows and a.key not in ("minilm", "bgem3"):
        p.error("окна посчитаны только для MiniLM и BGE-M3")
    if a.out and a.out.resolve() == (Path(__file__).resolve().parent / "data/vectors").resolve():
        p.error("выберите отдельную папку для нового опыта")
    model = SentenceTransformer(str(a.model.resolve()), local_files_only=True, device="cpu",
                                trust_remote_code=False, model_kwargs={"use_safetensors": True})
    print(a.key, model.get_sentence_embedding_dimension(), model.max_seq_length)
    selected = ["project"] if a.kg else [a.corpus] if a.corpus else list(FILES)
    for kind in selected:
        compare(model, a.key, kind, a.kg, a.out, a.key == "e5", a.windows, a.paragraphs)


if __name__ == "__main__":
    main()

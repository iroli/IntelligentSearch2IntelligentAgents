"""Слияние на своём корпусе. Вход — результаты глав 6, 7 и 8, выход — два списка кандидатов."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from fusion import CONSTANTS, MAIN, channels, merge, report, selection
from retrieval import DATA, Index, analyse, ids, load, ndcg


def credit_graph(questions, docs):
    """Первая проба. Совпадение с заголовком, затем прямые зависимости."""
    from rdflib import Graph, Namespace, RDFS
    g = Graph().parse(DATA/"credit/ontology.ttl")
    ns = Namespace("http://example.org/zachet.owl#")
    terms = {d: set(analyse(str(g.value(ns[d], RDFS.label)))) for d in docs if d.startswith(("T", "R"))}
    result = {}
    for q, (text, _) in questions.items():
        words = set(analyse(text))
        # Оценка по пересечению с заголовком без номера пункта.
        candidates = []
        for d, label in terms.items():
            useful = {w for w in label if not w[0].isdigit()}
            if useful & words:
                candidates.append((len(useful & words)/len(useful), d))
        ordered = []
        if candidates:
            root = max(candidates)[1]
            ordered.append(root)
            pattern = "SELECT ?d WHERE { ?x <http://example.org/zachet.owl#зависит_от> ?d }"
            other = {str(row[0]).rsplit("#", 1)[-1] for row in g.query(pattern, initBindings={"x": ns[root]})}
            ordered.extend(sorted((other & docs.keys())-{root}, key=lambda d: (-len(terms.get(d, set()) & words), d)))
        result[q] = ordered
    return result


def load_vectors(metadata, docs, qs):
    import numpy as np
    data = json.loads(metadata.read_text(encoding="utf-8"))
    texts = [r["название"]+". "+r["формулировка"] for r in docs.values()]
    queries = [q for q, _ in qs.values()]
    if data["prefix"]:
        texts, queries = ["passage: "+t for t in texts], ["query: "+t for t in queries]
    sig = sha256(json.dumps([texts, queries], ensure_ascii=False).encode("utf-8")).hexdigest()
    if sig != data["input_sha256"] or data["documents"] != list(docs) or data["questions"] != list(qs):
        raise ValueError("Изменились документы, вопросы или порядок строк")
    d = np.load(metadata.with_suffix(".npy"), allow_pickle=False)
    q = np.load(metadata.with_name(metadata.stem+"-q.npy"), allow_pickle=False)
    labels, index = list(docs), np.array(data["owner"])
    if (set(index) != set(range(len(docs))) or len(d) != len(index) or len(q) != len(qs)
            or any(not np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-4) for a in (q, d))):
        raise ValueError("Проверьте количество и нормы векторов")
    scores = q @ d.T
    all_scores = np.column_stack([scores[:, index == i].max(axis=1) for i in range(len(docs))])
    return data["model"], {k: [(labels[i], float(row[i])) for i in np.argsort(-row, kind="stable")[:100]]
            for k, row in zip(qs, all_scores)}


def run(kg, meta, graph=None):
    docs, qs, weights = load(folder=kg)
    if len({text.strip().casefold() for text, _ in qs.values()}) < len(qs):
        raise ValueError("При повторе вопроса отделите всю группу при проверке")
    if graph:
        linked = json.loads(graph.read_text(encoding="utf-8"))
    elif kg.resolve() == (DATA / "credit").resolve():
        linked = credit_graph(qs, docs)
    else:
        raise ValueError("Укажите выдачу графа --graph")
    if set(linked) != set(qs) or any(not isinstance(a, list) or len(set(a)) != len(a) or
                                    set(a)-docs.keys() for a in linked.values()):
        raise ValueError("В графовой выдаче нужны списки разных документов для каждого вопроса")
    index = Index(docs, weights)
    words = {k: index.search(t, k=100) for k, (t, _) in qs.items()}
    model, vectors = load_vectors(meta, docs, qs)
    triples = {k: [(d, 1-j/len(v[:100])) for j, d in enumerate(v[:100])] for k, v in linked.items()}
    runs = dict(zip(MAIN, [words, vectors, triples]))
    ranks = {c: {q: ids(r) for q, r in v.items()} for c, v in runs.items()}
    choices = {}
    for method, ks in [("rrf", CONSTANTS), ("minmax", (60,))]:
        chosen = selection(qs, runs, method, ks)
        choices[method] = chosen["held"]
        order = {}
        for q, (k, w) in chosen["held"].items():
            order[q] = ids(merge(channels(runs, q), method, k=k, weights=dict(zip(MAIN, w))))
        ranks[method] = order
    quality = {c: report(qs, r) for c, r in ranks.items()}
    scores = {q: {c: ndcg(r[q], g, 10) for c, r in ranks.items()} for q, (_, g) in qs.items()}
    # MAIN — внутренние имена из протокола на «Онегине». В отчёте указываем реальную модель.
    name = {"minilm": "MiniLM", "bgem3": "BGE-M3", "e5": "E5", "scirus": "SciRus-tiny"}.get(model, model)

    def labels(row):
        return {(name if k == MAIN[1] else k): v for k, v in row.items()}

    return dict(graph=linked, model=model, channels=list(labels(runs)), weights=choices, ranks=labels(ranks),
                quality=labels(quality), scores={q: labels(x) for q, x in scores.items()})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--kg", type=Path, required=True)
    p.add_argument("--vectors", type=Path, required=True, help="файл JSON из encode_demo.py")
    p.add_argument("--graph", type=Path, help="списки id документов по id вопроса")
    p.add_argument("--out", type=Path, required=True, help="новая папка")
    a = p.parse_args()
    if a.out.exists():
        p.error("Укажите новую папку, чтобы сохранить прежний опыт")
    result = run(a.kg, a.vectors, a.graph)
    a.out.mkdir(parents=True)
    for c, scores in result["quality"].items():
        print(c, "nDCG@10 и R@10", scores)
    for q, scores in result["scores"].items():
        print(q, *[round(v, 3) for v in scores.values()])
    names = dict(zip(result["channels"], ("words", "vector", "relations")))
    exports = [(names.get(k, k), v) for k, v in result["ranks"].items()]
    for k, v in [("report", result), ("graph", result["graph"]), *exports]:
        with (a.out/(k+".json")).open("x", encoding="utf-8") as out:
            json.dump(v, out, ensure_ascii=False, indent=1)
            out.write("\n")


if __name__ == "__main__":
    main()

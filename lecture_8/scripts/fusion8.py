#!/usr/bin/env python3
"""Опыты лекции 8: слияние выдач каналов поиска.

Выборки:
  onegin  16 запросов лекции 5 к строфам «Онегина» с градацией релевантности 2 и 1 (data/queries_onegin.csv);
  qa      16 вопросов лекции 7 с эталонными ответами, нужные строфы с релевантностью 1 (data/qa_onegin.csv);
  reg     16 запросов лекции 5 к положению о рецензировании (data/queries_Aprime.csv).
Каналы:
  BM25F   поиск по словам лекции 5, поле «название» с весом 2, поле текста с весом 1;
  BGE-M3  плотные векторы лекции 6, косинус;
  граф    канал графа лекции 7 (только «Онегин»): связывание запроса с узлами, обход связей, строфы найденных узлов;
  M3-слова, M3-токены  веса слов и векторы токенов той же модели BGE-M3 (scripts/m3.py), для опыта с тремя
          представлениями одной модели.
Слияние:
  RRF     сумма w_c / (k + ранг документа в выдаче канала c) [Cormack и др. 2009], k = 60, глубина выдачи 100;
  оценки  оценки канала приводятся к [0, 1] по наибольшей и наименьшей оценке его выдачи и складываются с весами
          [Fox, Shaw 1994]; у канала графа оценки нет, ему ставится 1 − (ранг − 1)/длина выдачи.
Все числа пишутся в data/fusion_numbers.json, выдачи каналов в data/runs_<выборка>.json.

Запуск: python3 scripts/fusion8.py
"""
import collections, csv, itertools, json, pathlib, re, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
sys.path.insert(0, str(HERE))
from search_bm25 import Index, Pipeline, load_qrels, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank  # noqa: E402

DEPTH = 100          # сколько мест выдачи каждого канала входит в слияние
K_RRF = 60           # константа RRF
OUT = {}


def read(name):
    return list(csv.DictReader(open(DATA / name, encoding="utf-8")))


# ---------------------------------------------------------------- выборки
def qa_qrels():
    return [(q["id"], q["вопрос"], {s: 1 for s in q["строфы"].split(";")}) for q in read("qa_onegin.csv")]


SAMPLES = {
    "onegin": {"название": "запросы к «Онегину»", "qrels": lambda: load_qrels(DATA / "queries_onegin.csv"),
               "emb_q": ("emb_onegin_q_bgem3.npy", 0), "m3_q": "onegin_q"},
    "qa": {"название": "вопросы к «Онегину»", "qrels": qa_qrels, "emb_q": ("emb_qa_bgem3.npy", 0), "m3_q": "qa_q"},
    "reg": {"название": "запросы к положению", "qrels": lambda: load_qrels(DATA / "queries_Aprime.csv"),
            "emb_q": ("emb_reg_q_bgem3.npy", 0), "m3_q": "reg_q"},
}


# ---------------------------------------------------------------- каналы
class Corpus:
    """Документы выборки и каналы поиска над ними. Канал возвращает список (документ, оценка) по убыванию оценки."""

    def __init__(self, sample):
        self.sample = sample
        if sample == "reg":
            rows = read("corpus_Aprime_standards.csv")
            self.ids = [r["id"] for r in rows]
            self.idx = Index([{"название": r["название"], "формулировка": r["формулировка"]} for r in rows],
                             Pipeline(), {"название": 2.0, "формулировка": 1.0}, self.ids)
            self.E = np.load(DATA / "emb_reg_bgem3.npy").astype(np.float32)
            self.m3_docs = "records"
            self.graph = None
        else:
            rows = read("onegin_stanzas.csv")
            self.ids = [r["id"] for r in rows]
            self.idx = Index([{"название": r["название"], "текст": r["текст"]} for r in rows], Pipeline(),
                             {"название": 2.0, "текст": 1.0}, self.ids)
            self.E = np.load(DATA / "emb_bgem3.npy").astype(np.float32)
            self.m3_docs = "stanzas"
            from onegin_graph import Onegin
            self.graph = Onegin()
        self.qrels = SAMPLES[sample]["qrels"]()
        f, off = SAMPLES[sample]["emb_q"]
        Q = np.load(DATA / f).astype(np.float32)
        self.qvec = {qid: Q[off + i] for i, (qid, _, _) in enumerate(self.qrels)}
        self.qnum = {qid: i for i, (qid, _, _) in enumerate(self.qrels)}
        self._m3 = None

    # каналы лекций 5–7
    def bm25f(self, q, qid):
        return self.idx.bm25f(q, k=DEPTH)

    def dense(self, q, qid):
        s = self.E @ self.qvec[qid]
        return [(self.ids[i], round(float(s[i]), 4)) for i in np.argsort(-s, kind="stable")[:DEPTH]]

    def graph_ch(self, q, qid):
        res, _ = self.graph.search(q, k=DEPTH)
        n = len(res)
        return [(d, round(1 - r / n, 4)) for r, d in enumerate(res)]

    # две другие головки BGE-M3
    def m3(self):
        if self._m3 is None:
            import m3
            sp = m3.load_sparse()
            self._m3 = {"sp_d": sp[self.m3_docs], "sp_q": sp[SAMPLES[self.sample]["m3_q"]],
                        "cb_d": m3.load_colbert(self.m3_docs), "cb_q": m3.load_colbert(SAMPLES[self.sample]["m3_q"]),
                        "mod": m3}
        return self._m3

    def m3_sparse(self, q, qid):
        M = self.m3(); qw = M["sp_q"][self.qnum[qid]]
        s = np.array([M["mod"].sparse_score(qw, d) for d in M["sp_d"]])
        return [(self.ids[i], round(float(s[i]), 4)) for i in np.argsort(-s, kind="stable")[:DEPTH] if s[i] > 0]

    def m3_colbert(self, q, qid):
        M = self.m3(); qv = M["cb_q"][self.qnum[qid]]
        s = np.array([M["mod"].colbert_score(qv, d) for d in M["cb_d"]])
        return [(self.ids[i], round(float(s[i]), 4)) for i in np.argsort(-s, kind="stable")[:DEPTH]]

    def channels(self, with_m3=False):
        ch = {"BM25F": self.bm25f, "BGE-M3": self.dense}
        if self.graph is not None:
            ch["граф"] = self.graph_ch
        if with_m3:
            ch.update({"M3-слова": self.m3_sparse, "M3-токены": self.m3_colbert})
        return ch

    def runs(self, with_m3=False):
        """Выдачи всех каналов: {канал: {запрос: [(документ, оценка)]}}."""
        return {c: {qid: f(q, qid) for qid, q, _ in self.qrels} for c, f in self.channels(with_m3).items()}


# ---------------------------------------------------------------- слияние
def rrf(lists, k=K_RRF, weights=None, depth=DEPTH):
    """lists: {канал: [документ, ...]}. Возвращает документы по убыванию суммы w/(k + ранг) и сами суммы.
    Равные суммы упорядочиваются по лучшему рангу документа в каналах."""
    sc, best = collections.defaultdict(float), {}
    for c, lst in lists.items():
        w = 1.0 if weights is None else weights.get(c, 1.0)
        if not w:
            continue
        for r, d in enumerate(lst[:depth], 1):
            sc[d] += w / (k + r)
            best[d] = min(best.get(d, r), r)
    return sorted(sc, key=lambda d: (-sc[d], best[d], d)), dict(sc)


def score_fusion(scored, weights=None, depth=DEPTH):
    """scored: {канал: [(документ, оценка)]}. Оценки каждого канала приводятся к [0, 1] и складываются с весами."""
    sc, best = collections.defaultdict(float), {}
    for c, lst in scored.items():
        w = 1.0 if weights is None else weights.get(c, 1.0)
        lst = lst[:depth]
        if not w or not lst:
            continue
        hi, lo = lst[0][1], lst[-1][1]
        for r, (d, s) in enumerate(lst, 1):
            sc[d] += w * ((s - lo) / (hi - lo) if hi > lo else 1.0)
            best[d] = min(best.get(d, r), r)
    return sorted(sc, key=lambda d: (-sc[d], best[d], d)), dict(sc)


# ---------------------------------------------------------------- метрики
def evaluate(ranked, qrels):
    """ranked: {запрос: [документ, ...]}. Средние метрики и NDCG@10 по запросам."""
    m = collections.defaultdict(float); per = {}
    for qid, _, rel in qrels:
        r = ranked[qid]
        n = ndcg_at_k(r, rel, 10); per[qid] = round(n, 3)
        m["NDCG@10"] += n
        m["R@10"] += recall_at_k(r, rel, 10)
        m["R@20"] += recall_at_k(r, rel, 20)
        m["MRR"] += reciprocal_rank(r, rel)
        m["P@5"] += precision_at_k(r, rel, 5)
    return {**{k: round(v / len(qrels), 3) for k, v in m.items()}, "по_запросам": per}


def first_rel_rank(r, rel):
    for i, d in enumerate(r, 1):
        if rel.get(d, 0) > 0:
            return i
    return None


def docs(run):
    return {qid: [d for d, _ in lst] for qid, lst in run.items()}


# ---------------------------------------------------------------- опыты
def experiment(sample):
    C = Corpus(sample)
    qrels = C.qrels
    have_m3 = (DATA / "m3_sparse.json").exists()
    runs = C.runs(with_m3=have_m3)
    main = [c for c in ("BM25F", "BGE-M3", "граф") if c in runs]
    res = {"название": SAMPLES[sample]["название"], "запросов": len(qrels), "каналы": {}, "RRF": {}, "оценки": {}}
    for c in runs:
        res["каналы"][c] = evaluate(docs(runs[c]), qrels)
    singles = {c: res["каналы"][c]["NDCG@10"] for c in main}
    best_single = max(singles, key=singles.get)
    res["лучший_канал"] = best_single
    res["лучший_на_каждом_запросе"] = round(float(np.mean(
        [max(res["каналы"][c]["по_запросам"][qid] for c in main) for qid, _, _ in qrels])), 3)

    # RRF и слияние по оценкам для всех наборов каналов
    for n in range(2, len(main) + 1):
        for combo in itertools.combinations(main, n):
            name = " + ".join(combo)
            fused = {qid: rrf({c: docs(runs[c])[qid] for c in combo})[0] for qid, _, _ in qrels}
            res["RRF"][name] = evaluate(fused, qrels)
            fused = {qid: score_fusion({c: runs[c][qid] for c in combo})[0] for qid, _, _ in qrels}
            res["оценки"][name] = evaluate(fused, qrels)
    full = " + ".join(main)

    # победы и поражения слияния всех каналов против лучшего одиночного канала
    def wtl(per_a, per_b):
        w = sum(1 for q in per_a if per_a[q] > per_b[q] + 1e-9)
        l = sum(1 for q in per_a if per_a[q] < per_b[q] - 1e-9)
        return {"лучше": w, "хуже": l, "наравне": len(per_a) - w - l}
    res["RRF_против_лучшего_канала"] = wtl(res["RRF"][full]["по_запросам"], res["каналы"][best_single]["по_запросам"])
    res["оценки_против_лучшего_канала"] = wtl(res["оценки"][full]["по_запросам"],
                                              res["каналы"][best_single]["по_запросам"])

    # чувствительность к константе k
    res["RRF_по_k"] = {}
    for k in (0, 1, 2, 5, 10, 20, 40, 60, 100, 200, 1000):
        fused = {qid: rrf({c: docs(runs[c])[qid] for c in main}, k=k)[0] for qid, _, _ in qrels}
        res["RRF_по_k"][str(k)] = evaluate(fused, qrels)["NDCG@10"]

    # веса каналов: подбор на всех запросах и честная оценка без одного запроса
    grid = [0, 0.5, 1, 2]
    combos = [dict(zip(main, w)) for w in itertools.product(grid, repeat=len(main)) if any(w)]
    per_combo = []
    for w in combos:
        fused = {qid: rrf({c: docs(runs[c])[qid] for c in main}, weights=w)[0] for qid, _, _ in qrels}
        per_combo.append(evaluate(fused, qrels)["по_запросам"])
    means = [np.mean(list(p.values())) for p in per_combo]
    best = int(np.argmax(means))
    loo = []
    for qid, _, _ in qrels:
        rest = [np.mean([p[q] for q in p if q != qid]) for p in per_combo]
        loo.append(per_combo[int(np.argmax(rest))][qid])
    res["веса"] = {"сетка": grid, "лучшие_на_всех": combos[best], "NDCG@10_на_тех_же_запросах": round(float(means[best]), 3),
                   "NDCG@10_без_одного_запроса": round(float(np.mean(loo)), 3)}

    # пересечение выдач и находки одного канала
    over = {}
    for a, b in itertools.combinations(main, 2):
        j = []
        for qid, _, _ in qrels:
            A, B = set(docs(runs[a])[qid][:10]), set(docs(runs[b])[qid][:10])
            if A or B:
                j.append(len(A & B) / len(A | B))
        over[f"{a} и {b}"] = round(float(np.mean(j)), 3)
    res["пересечение_первых_10"] = over
    only = collections.Counter()
    found_total = 0
    for qid, _, rel in qrels:
        found = {c: {d for d in docs(runs[c])[qid][:10] if rel.get(d, 0) > 0} for c in main}
        for c in main:
            others = set().union(*[found[o] for o in main if o != c])
            only[c] += len(found[c] - others)
        found_total += len(set().union(*found.values()))
    res["нужные_в_первых_10_только_у_канала"] = dict(only)
    res["нужных_в_первых_10_хотя_бы_у_одного"] = found_total
    res["нужных_всего"] = sum(sum(1 for g in rel.values() if g > 0) for _, _, rel in qrels)

    # место первой нужной строфы или записи в каждом канале и после слияния
    fused_full = {qid: rrf({c: docs(runs[c])[qid] for c in main})[0] for qid, _, _ in qrels}
    res["место_первой_нужной"] = {qid: {**{c: first_rel_rank(docs(runs[c])[qid], rel) for c in main},
                                        "RRF": first_rel_rank(fused_full[qid], rel)} for qid, q, rel in qrels}
    res["длина_выдачи"] = {c: {"в_среднем": round(float(np.mean([len(runs[c][qid]) for qid, _, _ in qrels])), 1),
                               "пустых": sum(1 for qid, _, _ in qrels if not runs[c][qid])} for c in main}

    # три представления BGE-M3 и их слияние
    if have_m3:
        m3c = ["BGE-M3", "M3-слова", "M3-токены"]
        res["M3"] = {}
        for combo in (("BGE-M3", "M3-слова"), ("BGE-M3", "M3-токены"), tuple(m3c)):
            fused = {qid: rrf({c: docs(runs[c])[qid] for c in combo})[0] for qid, _, _ in qrels}
            res["M3"]["RRF " + " + ".join(combo)] = evaluate(fused, qrels)
        ch = main + ["M3-слова", "M3-токены"]
        fused = {qid: rrf({c: docs(runs[c])[qid] for c in ch})[0] for qid, _, _ in qrels}
        res["M3"]["RRF " + " + ".join(ch)] = evaluate(fused, qrels)

    json.dump({c: runs[c] for c in runs}, open(DATA / f"runs_{sample}.json", "w", encoding="utf-8"),
              ensure_ascii=False)
    return res, C, runs


def example(sample, qid, C, runs, top=5):
    """Таблица мини-практики: первые места каналов, вклады RRF и слитая выдача одного запроса."""
    main = [c for c in ("BM25F", "BGE-M3", "граф") if c in runs]
    q = next(qq for i, qq, _ in C.qrels if i == qid)
    rel = next(r for i, _, r in C.qrels if i == qid)
    lists = {c: docs(runs[c])[qid] for c in main}
    fused, sc = rrf(lists)
    rows = []
    for d in fused[:top]:
        rows.append({"документ": d, "релевантность": rel.get(d, 0),
                     "места": {c: (lists[c].index(d) + 1 if d in lists[c][:DEPTH] else None) for c in main},
                     "вклады": {c: (round(1 / (K_RRF + lists[c].index(d) + 1), 5) if d in lists[c][:DEPTH] else 0)
                                for c in main},
                     "сумма": round(sc[d], 5)})
    return {"выборка": sample, "запрос": qid, "текст": q, "нужные": rel,
            "первые_места": {c: lists[c][:top] for c in main}, "слитая": rows,
            "NDCG@10": {**{c: round(ndcg_at_k(lists[c], rel, 10), 3) for c in main},
                        "RRF": round(ndcg_at_k(fused, rel, 10), 3)}}


def main():
    ex = {}
    for sample in SAMPLES:
        res, C, runs = experiment(sample)
        OUT[sample] = res
        main_ch = [c for c in ("BM25F", "BGE-M3", "граф") if c in runs]
        full = " + ".join(main_ch)
        print(f"\n== {sample}: {res['название']}")
        for c, v in res["каналы"].items():
            print(f"  {c:10s} NDCG@10 {v['NDCG@10']:.3f}  R@10 {v['R@10']:.3f}  R@20 {v['R@20']:.3f}  MRR {v['MRR']:.3f}")
        for name, v in res["RRF"].items():
            print(f"  RRF {name:28s} NDCG@10 {v['NDCG@10']:.3f}  R@10 {v['R@10']:.3f}  R@20 {v['R@20']:.3f}"
                  f"  | оценки {res['оценки'][name]['NDCG@10']:.3f}")
        print("  лучший на каждом запросе", res["лучший_на_каждом_запросе"], "лучший канал", res["лучший_канал"])
        print("  RRF против лучшего канала", res["RRF_против_лучшего_канала"], "оценки", res["оценки_против_лучшего_канала"])
        print("  k:", res["RRF_по_k"])
        print("  веса:", res["веса"])
        print("  пересечение:", res["пересечение_первых_10"], "только у канала:", res["нужные_в_первых_10_только_у_канала"],
              "найдено", res["нужных_в_первых_10_хотя_бы_у_одного"], "из", res["нужных_всего"])
        print("  длина выдачи:", res["длина_выдачи"])
        if "M3" in res:
            for name, v in res["M3"].items():
                print(f"  {name:45s} NDCG@10 {v['NDCG@10']:.3f}  R@10 {v['R@10']:.3f}")
        print("  место первой нужной:", {q: v for q, v in res["место_первой_нужной"].items()})
        ex[sample] = (C, runs)
    OUT["пример"] = [example("onegin", qid, *ex["onegin"]) for qid, _, _ in ex["onegin"][0].qrels]
    OUT["параметры"] = {"глубина_выдачи": DEPTH, "k": K_RRF}
    json.dump(OUT, open(DATA / "fusion_numbers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

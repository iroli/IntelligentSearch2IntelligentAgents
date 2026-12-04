#!/usr/bin/env python3
"""Опыты расширенной лекции 8: нормировки оценок, эффект согласия каналов, разбор ошибок RAG и выбор канала.

Части (по умолчанию все):
  norm     слияние по оценкам с тремя нормировками и CombMNZ [Fox, Shaw 1994]: наибольшая и наименьшая оценки,
           стандартизация (z), распределение среднее ± 3 стандартных отклонения (DBSF);
  chorus   эффект согласия [Vogt, Cottrell 1999]: доля нужных документов среди найденных в первой десятке одним,
           двумя и тремя каналами;
  errors   разбор ошибок RAG по звеньям на 16 вопросах: ошибка поиска (нужной строфы нет в контексте),
           ошибка генератора (строфа есть, ответ неверен), верный ответ, отказ;
  router   выбор канала по измеренному качеству: тип запроса определяется по виду запроса, для каждого типа
           берётся способ поиска с лучшим NDCG@10 на остальных запросах выборки (оценка без одного запроса).
Выдачи берутся из data/runs_*.json (scripts/fusion8.py), ответы из data/rag8_numbers.json (scripts/rag8.py).
Числа пишутся в data/extra_numbers.json.

Запуск: python3 scripts/extra8.py [norm] [chorus] [errors] [router]
"""
import collections, json, pathlib, re, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
sys.path.insert(0, str(HERE))
from fusion8 import DEPTH, SAMPLES, rrf, score_fusion  # noqa: E402
from search_bm25 import ndcg_at_k  # noqa: E402

PATH = DATA / "extra_numbers.json"
OUT = json.load(open(PATH, encoding="utf-8")) if PATH.exists() else {}
MAIN = ["BM25F", "BGE-M3", "граф"]
QWORDS = re.compile(r"^(кто|что|где|когда|как|какой|какая|какие|какое|каких|каким|сколько|чей|чья|чьё|чьи|куда|откуда|"
                    r"почему|зачем|может|можно|нужно|должен|должна|есть ли|ли)\b", re.I)


def load(sample):
    qrels = SAMPLES[sample]["qrels"]()
    runs = json.load(open(DATA / f"runs_{sample}.json", encoding="utf-8"))
    return qrels, runs, [c for c in MAIN if c in runs]


def docs(runs, c, q):
    return [d for d, _ in runs[c][q]]


def mean_ndcg(ranked, qrels):
    return round(float(np.mean([ndcg_at_k(ranked[q], rel, 10) for q, _, rel in qrels])), 3)


# ---------------------------------------------------------------- нормировки оценок
def normalized(lst, how):
    s = np.array([x for _, x in lst], dtype=float)
    if how == "минимум-максимум":
        lo, hi = s.min(), s.max()
        v = (s - lo) / (hi - lo) if hi > lo else np.ones_like(s)
    elif how == "z":
        sd = s.std()
        v = (s - s.mean()) / sd if sd > 0 else np.zeros_like(s)
    elif how == "DBSF":
        sd = s.std()
        lo, hi = s.mean() - 3 * sd, s.mean() + 3 * sd
        v = np.clip((s - lo) / (hi - lo), 0, 1) if hi > lo else np.ones_like(s)
    return {d: float(x) for (d, _), x in zip(lst, v)}


def fuse_scores(scored, how, mnz=False):
    sc, cnt = collections.defaultdict(float), collections.Counter()
    for c, lst in scored.items():
        lst = lst[:DEPTH]
        if not lst:
            continue
        for d, v in normalized(lst, how).items():
            sc[d] += v
            cnt[d] += 1
    if mnz:
        sc = {d: v * cnt[d] for d, v in sc.items()}
    return sorted(sc, key=lambda d: (-sc[d], d))


def part_norm():
    res = {}
    for s in SAMPLES:
        qrels, runs, ch = load(s)
        r = {"RRF": mean_ndcg({q: rrf({c: docs(runs, c, q) for c in ch})[0] for q, _, _ in qrels}, qrels)}
        for how in ("минимум-максимум", "z", "DBSF"):
            r[how] = mean_ndcg({q: fuse_scores({c: runs[c][q] for c in ch}, how) for q, _, _ in qrels}, qrels)
        r["CombMNZ"] = mean_ndcg({q: fuse_scores({c: runs[c][q] for c in ch}, "минимум-максимум", mnz=True)
                                  for q, _, _ in qrels}, qrels)
        res[s] = r
        print("norm", s, r)
    OUT["нормировки"] = res


# ---------------------------------------------------------------- эффект согласия
def part_chorus():
    res = {}
    for s in SAMPLES:
        qrels, runs, ch = load(s)
        by_n = collections.defaultdict(lambda: [0, 0])
        for q, _, rel in qrels:
            seen = collections.Counter()
            for c in ch:
                for d in docs(runs, c, q)[:10]:
                    seen[d] += 1
            for d, n in seen.items():
                by_n[n][0] += 1
                by_n[n][1] += int(rel.get(d, 0) > 0)
        res[s] = {str(n): {"документов": v[0], "нужных": v[1], "доля_нужных": round(v[1] / v[0], 3)}
                  for n, v in sorted(by_n.items())}
        print("chorus", s, res[s])
    OUT["согласие"] = res


# ---------------------------------------------------------------- разбор ошибок RAG
def part_errors():
    rag = json.load(open(DATA / "rag8_numbers.json", encoding="utf-8"))["по_вопросам"]
    res = {}
    for var, rows in rag.items():
        c = collections.Counter()
        for x in rows:
            if x["отказ"]:
                c["отказ"] += 1
            elif x["верно"]:
                c["верно"] += 1
            elif x["нужная_в_контексте"]:
                c["ошибка генератора"] += 1
            else:
                c["ошибка поиска"] += 1
        res[var] = {k: c.get(k, 0) for k in ("верно", "ошибка генератора", "ошибка поиска", "отказ")}
        print("errors", var, res[var])
    OUT["ошибки_по_звеньям"] = res


# ---------------------------------------------------------------- выбор канала по измеренному качеству
def qtype(text, graph_found):
    """Тип запроса по его виду, без разметки: вопрос, связь из графа, короткий запрос, длинная фраза."""
    t = text.strip()
    if graph_found:
        return "граф нашёл узел"
    if QWORDS.search(t) or t.endswith("?"):
        return "вопрос"
    return "короткий запрос" if len(t.split()) <= 3 else "длинная фраза"


def strategies(runs, ch, q):
    out = {c: docs(runs, c, q) for c in ch}
    out["RRF всех"] = rrf({c: docs(runs, c, q) for c in ch})[0]
    out["оценки всех"] = score_fusion({c: runs[c][q] for c in ch})[0]
    out["RRF слов и векторов"] = rrf({c: docs(runs, c, q) for c in ("BM25F", "BGE-M3")})[0]
    out["оценки слов и векторов"] = score_fusion({c: runs[c][q] for c in ("BM25F", "BGE-M3")})[0]
    return out


def part_router():
    res = {}
    for s in SAMPLES:
        qrels, runs, ch = load(s)
        per = {}                    # запрос -> способ -> NDCG@10
        types = {}
        for q, text, rel in qrels:
            st = strategies(runs, ch, q)
            per[q] = {name: ndcg_at_k(r, rel, 10) for name, r in st.items()}
            types[q] = qtype(text, "граф" in runs and bool(runs["граф"][q]))
        names = list(next(iter(per.values())))
        fixed = {n: round(float(np.mean([per[q][n] for q in per])), 3) for n in names}
        chosen, loo = {}, []
        for q in per:
            same = [x for x in per if x != q and types[x] == types[q]]
            pool = same if same else [x for x in per if x != q]
            best = max(names, key=lambda n: (np.mean([per[x][n] for x in pool]), -names.index(n)))
            chosen[q] = best
            loo.append(per[q][best])
        graph_rule = []
        for q in per:
            graph_rule.append(per[q]["RRF всех"] if types[q] == "граф нашёл узел" else per[q]["оценки слов и векторов"])
        best_single = max((n for n in names if n in ch), key=lambda n: fixed[n])
        by_type = {t: {n: round(float(np.mean([per[q][n] for q in per if types[q] == t])), 3) for n in names}
                   for t in sorted(set(types.values()))}
        res[s] = {"типы": dict(collections.Counter(types.values())), "тип_запроса": types,
                  "способы": fixed, "лучший_канал": best_single, "качество_по_типам": by_type,
                  "маршрутизатор_без_одного_запроса": round(float(np.mean(loo)), 3),
                  "выбор": chosen, "выбор_по_типам": {t: dict(collections.Counter(chosen[q] for q in per if types[q] == t))
                                                       for t in set(types.values())},
                  "граф_как_маршрутизатор": round(float(np.mean(graph_rule)), 3) if "граф" in ch else None,
                  "лучший_способ_на_запросе": round(float(np.mean([max(per[q].values()) for q in per])), 3)}
        print("router", s, {k: v for k, v in res[s].items() if k not in ("тип_запроса", "выбор")})
    OUT["маршрутизатор"] = res


if __name__ == "__main__":
    parts = sys.argv[1:] or ["norm", "chorus", "errors", "router"]
    for p in parts:
        {"norm": part_norm, "chorus": part_chorus, "errors": part_errors, "router": part_router}[p]()
    json.dump(OUT, open(PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

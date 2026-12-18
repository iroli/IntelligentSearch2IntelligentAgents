"""Тестовая выборка вопросов по графу и оценка каналов поиска (лекции 5 и 8).

Вопросы строятся автоматически из графа знаний, ручной разметки нет. Ответ берётся из графа; релевантными
считаются фрагменты статьи о сущности (или фрагменты нужной главы), в тексте которых встречается основа ответа.
Шаблоны: факультет, родители, место, заклинание, организация, первая глава.

Выход: data/eval_questions.jsonl, data/search_numbers.json.
Запуск: python3 scripts/eval_search.py [--build] [--modes words,vector,graph,hybrid]
"""
import argparse
import collections
import json
import math
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import hp_search as S  # noqa: E402

DATA = S.DATA
PER_TEMPLATE = 30


def stems(text):
    return set(S._load()["pipe"](text))


def gold_passages(source, answers, also_name=None):
    """Фрагменты источника, где есть основы хотя бы одного ответа (и имени субъекта, если задано)."""
    st = S._load()
    out = []
    for i in st["by_source"].get(source, []):
        p = st["passages"][i]
        tokens = stems(p["text"])
        if any(stems(a) and stems(a) <= tokens for a in answers) and (also_name is None or stems(also_name) & tokens):
            out.append(p["id"])
    return out


def build(seed=11):
    st = S._load()
    rnd = random.Random(seed)
    sp = lambda q: S.sparql(q, limit=5000)  # noqa: E731
    qs = []

    def take(rows, make):
        rows = list(rows)
        rnd.shuffle(rows)
        n = 0
        for r in rows:
            q = make(r)
            if q and q["gold"]:
                qs.append(q)
                n += 1
            if n >= PER_TEMPLATE:
                break

    ent_by_label = {e["title"]: e for e in st["entities"].values()}

    # 1. факультет
    take(sp("SELECT ?x ?h WHERE { ?x hp:учился_на_факультете ?h }"),
         lambda r: {"template": "факультет", "question": f"На каком факультете Хогвартса учился персонаж {r[0]}?",
                    "answer": [r[1]], "entity": r[0], "gold": gold_passages(ent_by_label[r[0]]["id"], [r[1]])})
    # 2. родители
    par = collections.defaultdict(list)
    for x, y in sp("SELECT ?x ?y WHERE { ?x hp:родитель ?y }"):
        par[x].append(y)
    take(par.items(), lambda r: {"template": "родители", "question": f"Кто родители персонажа {r[0]}?", "answer": r[1],
                                 "entity": r[0], "gold": gold_passages(ent_by_label[r[0]]["id"], r[1])})
    # 3. место
    take(sp("SELECT ?x ?y WHERE { ?x hp:находится_в ?y . ?x a hp:Место }"),
         lambda r: {"template": "место", "question": f"Где находится {r[0]}?", "answer": [r[1]], "entity": r[0],
                    "gold": gold_passages(ent_by_label[r[0]]["id"], [r[1]])})
    # 4. заклинание: по формуле, без названия статьи
    def spell(r):
        e = ent_by_label.get(r[0])
        formula = r[1].strip("'\" «»")
        if not e or not formula or stems(formula) & stems(e["title"]):
            return None
        return {"template": "заклинание", "question": f"Что делает заклинание «{formula}»?", "answer": [r[0]],
                "entity": r[0], "gold": [st["passages"][i]["id"] for i in st["by_source"].get(e["id"], [])][:6]}
    take(sp("SELECT ?x ?f WHERE { ?x hp:формула ?f }"), spell)
    # 5. организация
    take(sp("SELECT ?x ?o WHERE { ?x hp:член_организации ?o . ?o a hp:Организация }"),
         lambda r: {"template": "организация", "question": f"В какой организации состоял персонаж {r[0]}?",
                    "answer": [r[1]], "entity": r[0], "gold": gold_passages(ent_by_label[r[0]]["id"], [r[1]])})
    # 6. первая глава романа, где персонаж действует
    def first_chapter(e):
        if len(e["appears_in"]) < 3 or e["type"] != "Персонаж":
            return None
        cid = e["appears_in"][0]
        c = st["chapter_by_id"][cid]
        book = st["books"][int(cid.split("_")[1]) - 1]["title"]
        return {"template": "первая глава", "question": f"В какой главе романа «{book}» впервые действует {e['title']}?",
                "answer": [c["title"]], "entity": e["title"], "gold": gold_passages(cid, [e["title"]], also_name=e["title"]) or
                [st["passages"][i]["id"] for i in st["by_source"].get(cid, []) if stems(e["title"].split()[0]) & stems(st["passages"][i]["text"])]}
    take([e for e in st["entities"].values()], first_chapter)

    for n, q in enumerate(qs):
        q["id"] = f"q{n:03d}"
    with open(DATA / "eval_questions.jsonl", "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print("вопросов:", len(qs), dict(collections.Counter(q["template"] for q in qs)))
    return qs


def rank(question, mode, k=10):
    """Каналы основного поиска и дополнения: tfidf, rerank (перекрёстный кодировщик), ppr (персонализированный PageRank)."""
    if mode in ("tfidf", "rerank", "ppr"):
        import hp_extras as X
        return getattr(X, mode)(question, k)
    return S.ranked(question, mode, k)


def metrics(ranked, gold):
    gold = set(gold)
    rr = next((1 / r for r, d in enumerate(ranked, 1) if d in gold), 0.0)
    dcg = sum(1 / math.log2(r + 1) for r, d in enumerate(ranked[:10], 1) if d in gold)
    idcg = sum(1 / math.log2(r + 1) for r in range(1, min(len(gold), 10) + 1))
    return {"P@5": len(set(ranked[:5]) & gold) / 5, "R@5": float(bool(set(ranked[:5]) & gold)), "R@10": float(bool(set(ranked[:10]) & gold)), "MRR": rr,
            "nDCG@10": dcg / idcg if idcg else 0.0}


def evaluate(qs, modes):
    out = {}
    for mode in modes:
        per = collections.defaultdict(list)
        for q in qs:
            m = metrics(rank(q["question"], mode, 10), q["gold"])
            per["все"].append(m)
            per[q["template"]].append(m)
        out[mode] = {t: {k: round(sum(x[k] for x in ms) / len(ms), 3) for k in ms[0]} | {"n": len(ms)} if False else
                     dict({k: round(sum(x[k] for x in ms) / len(ms), 3) for k in ms[0]}, n=len(ms)) for t, ms in per.items()}
        a = out[mode]["все"]
        print(f"{mode:7s} R@5 {a['R@5']:.3f}  R@10 {a['R@10']:.3f}  MRR {a['MRR']:.3f}  nDCG@10 {a['nDCG@10']:.3f}")
    return out


def answer_level(qs):
    """Оценка ответа (лекции 7–8). «Ответ в контексте»: основы ответа из графа есть в первых пяти фрагментах гибрида —
    потолок генератора, который отвечает по найденному тексту. «Маршрутизатор»: вопрос о фактах уходит в граф
    (get_entity, первая глава), остальное — в гибридный поиск; ответ верен, если ответ из графа есть в полученном."""
    import hp_agent as A
    st = S._load()
    per = collections.defaultdict(lambda: {"в_контексте": 0, "маршрутизатор": 0, "n": 0})
    for q in qs:
        ctx = " ".join(st["by_pid"][p]["text"] for p in S.ranked(q["question"], "hybrid", 5))
        cstems = stems(ctx)
        in_ctx = all(stems(a) <= cstems for a in q["answer"])
        ch = A.route(q["question"])
        got = ""
        if ch in ("граф", "глава"):
            eid = next((e["id"] for e in st["entities"].values() if e["title"] == q["entity"]), None)
            if eid:
                ent = S.entity(eid)
                got = json.dumps(ent["факты"], ensure_ascii=False) + " " + str(ent.get("первая_глава"))
        else:
            got = ctx
        gstems = stems(got)
        routed = all(stems(a) <= gstems for a in q["answer"])
        for t in ("все", q["template"]):
            per[t]["в_контексте"] += in_ctx
            per[t]["маршрутизатор"] += routed
            per[t]["n"] += 1
    out = {t: {"ответ_в_контексте@5": round(v["в_контексте"] / v["n"], 3), "маршрутизатор": round(v["маршрутизатор"] / v["n"], 3), "n": v["n"]}
           for t, v in per.items()}
    print("ответ в контексте@5:", out["все"]["ответ_в_контексте@5"], "| маршрутизатор:", out["все"]["маршрутизатор"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--modes", default="words,tfidf,vector,graph,ppr,hybrid,rerank")
    args = ap.parse_args()
    path = DATA / "eval_questions.jsonl"
    qs = build() if args.build or not path.exists() else [json.loads(x) for x in open(path, encoding="utf-8")]
    modes = args.modes.split(",")
    if "vector" in modes and not S._model():
        print("векторы недоступны:", S._load().get("model_error"))
        modes = [m for m in modes if m != "vector"]
    res = evaluate(qs, modes)
    res["_ответ"] = answer_level(qs)
    (DATA / "search_numbers.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

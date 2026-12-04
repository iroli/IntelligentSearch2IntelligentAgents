#!/usr/bin/env python3
"""Опыты графового поиска и GraphRAG (лекция 7).

reg          граф «зависит от» положения о рецензировании: три записи BGE-M3 и они же с зависимостями
             на один и два шага; полнота и точность контекста против стольких же записей BGE-M3
onegin       канал графа на 16 запросах к «Онегину»: связывание запроса с узлами и связями графа
             (кандидаты по подписи, переранжирование по свойствам), обход, строфы событий;
             NDCG@10 против BM25F и BGE-M3 лекции 6
chain        «Что привело к гибели Ленского»: цепочка причин по связи «привело к» против стольких же строф BGE-M3 и BM25F, сколько вернул граф
communities  сообщества алгоритмом Лувена на графе сущностей, сводки сообществ, глобальный вопрос
             о сюжетных линиях: сколько сообществ покрывает выдача BGE-M3
cost         извлечение троек моделью Qwen2.5-0.5B-Instruct из пяти строф: время на строфу и выдача
answers      ответы модели на запрос o16 по трём строфам BGE-M3 и по фактам графа, глобальный ответ по сводкам сообществ
Граф «Онегина» взят из туториала по SPARQL: ручная разметка data/onegin_relations.ttl
и текстовый слой data/onegin_text.ttl с упоминаниями героев.
Числа пишутся в data/graph_numbers.json, выдача модели в data/graph_llm.json.
Запуск: python3 -u scripts/graph_experiments.py reg onegin chain communities cost
"""
import sys, csv, json, re, time, pathlib
import numpy as np
import networkx as nx
import rdflib

HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent; DATA = ROOT / "data"
sys.path.insert(0, str(HERE))
from search_bm25 import Pipeline, Index, load_qrels, ndcg_at_k

OUT_PATH = DATA / "graph_numbers.json"
OUT = json.load(open(OUT_PATH, encoding="utf-8")) if OUT_PATH.exists() else {}
PIPE = Pipeline()
IDS_EMB = json.load(open(DATA / "emb_ids.json", encoding="utf-8"))


def stems(text):
    return set(PIPE(text))


def sh(x):
    return str(x).split("#")[-1].split("/")[-1]


# ------------------------------------------------------------------ положение о рецензировании
def reg():
    rows = list(csv.DictReader(open(DATA / "corpus_Aprime_standards.csv", encoding="utf-8")))
    ids = [r["id"] for r in rows]
    G = nx.DiGraph()
    G.add_nodes_from(ids)
    for r in rows:
        for d in [x.strip() for x in r["зависит_от"].split(";") if x.strip()]:
            G.add_edge(r["id"], d)                     # запись зависит от d
    E = np.load(DATA / "emb_reg_bgem3.npy"); Q = np.load(DATA / "emb_reg_q_bgem3.npy")
    qrels = load_qrels(DATA / "queries_Aprime.csv")
    rec = lambda C, rel: len(set(C) & set(rel)) / len(rel)
    prec = lambda C, rel: len(set(C) & set(rel)) / len(C)
    per, agg = {}, {k: [] for k in ("top3", "top5", "hop1", "same_size1", "hop2", "same_size2", "top1_deps", "same_size_t1")}
    for j, (qid, q, rel) in enumerate(qrels):
        rank = [ids[i] for i in np.argsort(-(E @ Q[j]))]
        c3 = rank[:3]
        h1 = list(dict.fromkeys(c3 + [d for c in c3 for d in G.successors(c)]))
        h2 = list(dict.fromkeys(h1 + [d for c in h1 for d in G.successors(c)]))
        t1 = list(dict.fromkeys(rank[:1] + list(G.successors(rank[0]))))
        sets = {"top3": c3, "top5": rank[:5], "hop1": h1, "same_size1": rank[:len(h1)], "hop2": h2, "same_size2": rank[:len(h2)],
                "top1_deps": t1, "same_size_t1": rank[:len(t1)]}
        per[qid] = {k: {"записи": v, "полнота": round(rec(v, rel), 3), "точность": round(prec(v, rel), 3)} for k, v in sets.items()}
        for k, v in sets.items():
            agg[k].append((rec(v, rel), prec(v, rel), len(v)))
    summary = {k: {"полнота": round(float(np.mean([a for a, _, _ in v])), 3), "точность": round(float(np.mean([b for _, b, _ in v])), 3),
                   "записей": round(float(np.mean([c for _, _, c in v])), 1)} for k, v in agg.items()}
    wins = {"граф_лучше": [q for q in per if per[q]["hop1"]["полнота"] > per[q]["same_size1"]["полнота"]],
            "векторы_лучше": [q for q in per if per[q]["hop1"]["полнота"] < per[q]["same_size1"]["полнота"]]}
    OUT["reg"] = {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "summary": summary, "per_query": per, "wins": wins,
                  "q02_deps": sorted(G.successors("R65"))}
    print("reg", json.dumps(summary, ensure_ascii=False))


# ------------------------------------------------------------------ граф «Онегина»
class Onegin:
    ENT_TYPES = {"ГлавныйГерой", "Второстепенный", "Место", "Праздник", "Объяснение", "Событие", "Письмо"}
    SKIP = {"type", "label", "altLabel", "вСтрофах", "глава", "subClassOf", "subPropertyOf"}

    def __init__(self):
        self.g = rdflib.Graph(); self.g.parse(DATA / "onegin_relations.ttl")
        self.t = rdflib.Graph(); self.t.parse(DATA / "onegin_text.ttl")
        rows = list(csv.DictReader(open(DATA / "onegin_stanzas.csv", encoding="utf-8")))
        self.order = {r["id"]: k for k, r in enumerate(rows)}
        self.first = {r["id"]: r["название"] for r in rows}
        self.labels, self.kind, self.main = {}, {}, {}
        for s, p, o in self.g:
            if sh(p) in ("label", "altLabel") and isinstance(o, rdflib.Literal):
                self.labels.setdefault(sh(s), []).append(str(o))
            if sh(p) == "label" and isinstance(o, rdflib.Literal):
                self.main[sh(s)] = str(o)
            if sh(p) == "type":
                self.kind.setdefault(sh(s), set()).add(sh(o))
        ev_types = {"Праздник", "Объяснение", "Событие", "Письмо"}
        self.ents = sorted(e for e, k in self.kind.items() if k & self.ENT_TYPES)
        self.events = sorted(e for e in self.ents if self.kind[e] & ev_types)
        ents = set(self.ents)
        self.facts = sorted({(sh(s), sh(p), sh(o)) for s, p, o in self.g
                             if sh(p) not in self.SKIP and sh(s) in ents and sh(o) in ents})
        self.stanzas = {}
        for s, p, o in self.g:
            if sh(p) == "вСтрофах":
                self.stanzas.setdefault(sh(s), []).append(self.sid(o))
        self.mentions = {}
        for s, p, o in self.t:
            if sh(p) == "упомянут":
                self.mentions.setdefault(sh(s), []).append(self.sid(o))
        for d in (self.stanzas, self.mentions):
            for k in d:
                d[k] = sorted(set(d[k]), key=lambda x: self.order.get(x, 10 ** 6))

    @staticmethod
    def sid(uri):
        return sh(uri).replace("строфа_", "").replace("_", ".")

    def label(self, e):
        return self.main.get(e) or self.labels.get(e, [e])[0]

    def objects(self, s, p):
        return [o for (a, b, o) in self.facts if a == s and b == p]

    def link(self, text, pool=None):
        """Кандидаты по подписи, затем переранжирование по свойству «автор»."""
        q = stems(text); out = []
        for e in (pool or self.ents):
            best = (0.0, 0)
            for l in self.labels.get(e, []):
                ls = stems(l)
                if ls:
                    best = max(best, (len(q & ls) / len(ls), len(q & ls)))
            if best[1] >= 1 and best[0] >= 0.5:
                bonus = 0.5 if any(stems(" ".join(self.labels.get(a, []))) & q for a in self.objects(e, "автор")) else 0.0
                out.append({"узел": e, "подпись": self.label(e), "по_подписи": round(best[0], 2), "по_автору": bonus,
                            "итог": round(best[0] + bonus, 2)})
        return sorted(out, key=lambda x: (-x["итог"], x["узел"]))

    RELATIONS = [("ответНа", re.compile(r"\bответ\w*\b.*?\bна\b(?P<obj>.+)", re.I)),
                 ("привелоК", re.compile(r"\bпривел\w*\b.*?\bк\b(?P<obj>.+)", re.I))]

    def search(self, text, k=10):
        """Канал графа: связь из запроса, связывание объекта, обход; строфы событий и упоминаний."""
        trace = {"запрос": text}
        for prop, pat in self.RELATIONS:
            m = pat.search(text)
            if m:
                obj = self.link(m.group("obj"), self.events)
                trace.update({"связь": prop, "объект_фраза": m.group("obj").strip(), "кандидаты": obj[:3]})
                if obj:
                    target = obj[0]["узел"]
                    if prop == "привелоК":
                        H = nx.DiGraph([(a, o) for a, b, o in self.facts if b == "привелоК"])
                        dist = nx.single_source_shortest_path_length(H.reverse(), target) if target in H else {target: 0}
                        nodes = sorted(dist, key=lambda x: dist[x])
                    else:
                        nodes = [a for a, b, o in self.facts if b == prop and o == target]
                    trace["узлы"] = nodes
                    return self.collect(nodes, k), trace
        cands = self.link(text)
        trace["кандидаты"] = cands[:5]
        nodes = [c["узел"] for c in cands if c["узел"] in self.events] or [c["узел"] for c in cands]
        trace["узлы"] = nodes
        return self.collect(nodes, k), trace

    def collect(self, nodes, k):
        out = []
        for n in nodes:
            for s in self.stanzas.get(n, []) if n in self.events else self.mentions.get(n, []):
                if s not in out:
                    out.append(s)
        return out[:k]


def onegin():
    og = Onegin()
    qrels = load_qrels(DATA / "queries_onegin.csv")
    ev = json.load(open(DATA / "eval_onegin.json", encoding="utf-8"))["per_query"]
    per, traces = {}, {}
    for qid, q, rel in qrels:
        res, tr = og.search(q)
        per[qid] = {"граф": round(ndcg_at_k(res, rel, 10), 3), "BM25F": ev["BM25F"][qid], "BGE-M3": ev["bgem3"][qid],
                    "выдача": res}
        traces[qid] = tr
    mean = lambda key: round(float(np.mean([v[key] for v in per.values()])), 3)
    OUT["onegin"] = {"per_query": per, "traces": traces, "mean": {k: mean(k) for k in ("граф", "BM25F", "BGE-M3")},
                     "graph_size": {"сущностей": len(og.ents), "событий": len(og.events), "фактов": len(og.facts)},
                     "best_of": round(float(np.mean([max(v["граф"], v["BM25F"], v["BGE-M3"]) for v in per.values()])), 3)}
    print("onegin", {q: (v["граф"], v["BM25F"], v["BGE-M3"]) for q, v in per.items()}, OUT["onegin"]["mean"])


def chain():
    og = Onegin()
    rows = list(csv.DictReader(open(DATA / "onegin_stanzas.csv", encoding="utf-8")))
    ids = [r["id"] for r in rows]
    S = np.load(DATA / "emb_bgem3.npy"); Qv = np.load(DATA / "emb_onegin_q_bgem3.npy")
    q = IDS_EMB["extra_onegin"]["x01"]
    res, tr = og.search(q, k=20)
    chain_nodes = tr["узлы"]
    depth = len(res)                     # слова и векторы получают столько строф, сколько вернул граф
    bge = [ids[i] for i in np.argsort(-(S @ Qv[IDS_EMB["onegin_query_ids"].index("x01")]))[:depth]]
    idx = Index([{"название": r["название"], "текст": r["текст"]} for r in rows], Pipeline(), {"название": 2.0, "текст": 1.0}, ids)
    bm = [d for d, _ in idx.bm25f(q, k=depth)]
    cover = lambda C: [n for n in chain_nodes if set(og.stanzas.get(n, [])) & set(C)]
    OUT["chain"] = {"вопрос": q, "цепочка": [{"узел": n, "подпись": og.label(n), "строфы": og.stanzas.get(n, [])} for n in chain_nodes],
                    "глубина": depth, "граф_строфы": res, "BGE-M3_строфы": bge, "BM25F_строфы": bm,
                    "граф_в_первых_десяти": len(cover(res[:10])),
                    "покрытие": {"граф": len(cover(res)), "BGE-M3": len(cover(bge)), "BM25F": len(cover(bm)), "звеньев": len(chain_nodes)},
                    "покрытые_BGE": cover(bge), "покрытые_BM25F": cover(bm), "trace": tr}
    print("chain", OUT["chain"]["покрытие"], [og.label(n) for n in chain_nodes])


def communities():
    og = Onegin()
    H = nx.Graph()
    H.add_nodes_from(og.ents)
    for a, b, o in og.facts:
        w = H[a][o]["weight"] + 1 if H.has_edge(a, o) else 1
        H.add_edge(a, o, weight=w, rel=b)
    levels = {}
    for res in (1.0, 2.0):
        cs = [sorted(c) for c in nx.community.louvain_communities(H, weight="weight", seed=7, resolution=res)]
        cs.sort(key=lambda c: (-len(c), c[0]))
        levels[str(res)] = cs
    comms = levels["1.0"]
    node_comm = {n: i for i, c in enumerate(comms) for n in c}
    summ = []
    for i, c in enumerate(comms):
        ev = sorted([n for n in c if n in og.events], key=lambda n: min((og.order.get(s, 999) for s in og.stanzas.get(n, [])), default=999))
        people = [n for n in c if og.kind.get(n, set()) & {"ГлавныйГерой", "Второстепенный"}]
        places = [n for n in c if "Место" in og.kind.get(n, set())]
        st = sorted({s for n in ev for s in og.stanzas.get(n, [])}, key=lambda s: og.order.get(s, 999))
        chapters = sorted({int(s.split(".")[0]) for s in st})
        facts = [(a, b, o) for a, b, o in og.facts if a in c and o in c]
        text = (f"Герои: {', '.join(og.label(n) for n in people) or 'нет'}. События: {', '.join(og.label(n) for n in ev) or 'нет'}. "
                f"Места: {', '.join(og.label(n) for n in places) or 'нет'}. Главы: {', '.join(map(str, chapters)) or 'нет'}.")
        summ.append({"номер": i + 1, "узлы": c, "герои": people, "события": ev, "места": places, "главы": chapters,
                     "строф": len(st), "фактов": len(facts), "сводка": text,
                     "факты_текстом": [f"{og.label(a)} — {og.labels.get(b, [b])[0]} — {og.label(o)}" for a, b, o in facts]})
    rows = list(csv.DictReader(open(DATA / "onegin_stanzas.csv", encoding="utf-8")))
    ids = [r["id"] for r in rows]
    S = np.load(DATA / "emb_bgem3.npy"); Qv = np.load(DATA / "emb_onegin_q_bgem3.npy")
    q = IDS_EMB["extra_onegin"]["x03"]
    stanza_comm = {}
    for n, sts in list(og.stanzas.items()) + list(og.mentions.items()):
        if n in node_comm:
            for s in sts:
                stanza_comm.setdefault(s, set()).add(node_comm[n])
    covered = {}
    rank = [ids[i] for i in np.argsort(-(S @ Qv[IDS_EMB["onegin_query_ids"].index("x03")]))]
    ev_of = {}
    for n in og.events:
        for st_ in og.stanzas.get(n, []):
            ev_of.setdefault(st_, set()).add(n)
    for k in (5, 10, 20):
        covered[f"BGE-M3_top{k}_сообществ"] = len(set().union(*[stanza_comm.get(s, set()) for s in rank[:k]]))
        covered[f"BGE-M3_top{k}_событий"] = len(set().union(*[ev_of.get(s, set()) for s in rank[:k]]))
    covered["событий_всего"] = len(og.events)
    with_events = [s for s in summ if s["события"]]
    OUT["communities"] = {"алгоритм": "Лувен, networkx, seed 7, resolution 1.0", "узлов": H.number_of_nodes(), "рёбер": H.number_of_edges(),
                          "сообществ": len(comms), "с_событиями": len(with_events), "сводки": summ,
                          "глобальный_вопрос": q, "покрытие": covered, "BGE-M3_top10": rank[:10],
                          "модульность": round(nx.community.modularity(H, comms, weight="weight"), 3),
                          "уровень_2": [{"узлы": c, "подписи": [og.label(n) for n in c]} for c in levels["2.0"]],
                          "модульность_уровень_2": round(nx.community.modularity(H, levels["2.0"], weight="weight"), 3)}
    print("communities", len(comms), [len(c) for c in comms], covered)
    for s in summ:
        print("  ", s["номер"], s["сводка"])


def cost():
    from llm7 import local_chat
    chat, info = local_chat()
    rows = {r["id"]: r for r in csv.DictReader(open(DATA / "onegin_stanzas.csv", encoding="utf-8"))}
    sample = ["4.XII", "5.XXV", "6.IX", "6.XXX", "8.XLVII"]
    system = "Ты извлекаешь факты из текста. Отвечай по-русски."
    prompt = ("Выпиши героев и события этой строфы «Евгения Онегина» в виде троек «субъект | связь | объект», "
              "по одной тройке в строке, не больше пяти троек.\n\nСтрофа:\n")
    out, times = [], []
    for sid in sample:
        t0 = time.perf_counter()
        a = chat([{"role": "system", "content": system}, {"role": "user", "content": prompt + rows[sid]["текст"]}], max_tokens=120)
        times.append(time.perf_counter() - t0)
        out.append({"строфа": sid, "ответ": a})
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    tokens = sum(len(tok(r["текст"])["input_ids"]) for r in rows.values())
    per_call = float(np.mean(times))
    OUT["cost"] = {"model": info, "строф_в_пробе": len(sample), "с_на_строфу": round(per_call, 1),
                   "оценка_на_360_строф_мин": round(per_call * 360 / 60, 1), "токенов_в_тексте_романа": tokens,
                   "ручная_разметка_троек": len(Onegin().facts)}
    json.dump({"model": info, "prompt": prompt, "extraction": out}, open(DATA / "graph_llm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("cost", OUT["cost"])
    for o in out:
        print("  ", o["строфа"], o["ответ"][:200].replace("\n", " / "))


SYSTEM_ONEGIN = ("Ты отвечаешь на вопросы о романе «Евгений Онегин» только по данным ниже. Отвечай по-русски, "
                 "одним-двумя предложениями, и указывай номера строф в квадратных скобках.")
SYSTEM_GLOBAL = ("Ты отвечаешь на вопросы о романе «Евгений Онегин» только по сводкам ниже. Отвечай по-русски "
                 "кратким списком, одна строка на сюжетную линию.")


def vector_context(og, qkey, k=3):
    rows = {r["id"]: r for r in csv.DictReader(open(DATA / "onegin_stanzas.csv", encoding="utf-8"))}
    ids = list(rows)
    S = np.load(DATA / "emb_bgem3.npy"); Qv = np.load(DATA / "emb_onegin_q_bgem3.npy")
    top = [ids[i] for i in np.argsort(-(S @ Qv[IDS_EMB["onegin_query_ids"].index(qkey)]))[:k]]
    return top, "\n".join(f"[{s}] {rows[s]['текст']}" for s in top)


def graph_context(og, node, k_text=1):
    rows = {r["id"]: r for r in csv.DictReader(open(DATA / "onegin_stanzas.csv", encoding="utf-8"))}
    facts = [f"{og.label(a)} | {og.labels.get(b, [b])[0]} | {og.label(o)}" for a, b, o in og.facts if a == node or o == node]
    st = og.stanzas.get(node, [])
    lines = ["Факты графа:"] + facts + [f"{og.label(node)} | рассказано в строфах | {', '.join(st)}", "", "Текст строфы:"]
    lines += [f"[{s}] {rows[s]['текст']}" for s in st[:k_text]]
    return st, "\n".join(lines)


def answers():
    from llm7 import local_chat
    chat, info = local_chat()
    og = Onegin()
    q = "ответ Онегина на письмо Татьяны"
    question = "Как Онегин ответил на письмо Татьяны и где об этом рассказано?"
    vtop, vctx = vector_context(og, "o16")
    gst, gctx = graph_context(og, "объяснение_в_саду")
    ask = lambda ctx: chat([{"role": "system", "content": SYSTEM_ONEGIN},
                            {"role": "user", "content": "Данные:\n" + ctx + "\n\nВопрос: " + question}], max_tokens=90)
    comm = GR_summaries()
    gl = chat([{"role": "system", "content": SYSTEM_GLOBAL},
               {"role": "user", "content": "Сводки сообществ графа:\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(comm)) +
                "\n\nВопрос: " + IDS_EMB["extra_onegin"]["x03"]}], max_tokens=160)
    rec = json.load(open(DATA / "graph_llm.json", encoding="utf-8")) if (DATA / "graph_llm.json").exists() else {}
    rec["answers"] = {"model": info, "question": question,
                      "vector": {"строфы": vtop, "ответ": ask(vctx)},
                      "graph": {"строфы": gst, "ответ": ask(gctx)},
                      "global": {"ответ": gl}}
    json.dump(rec, open(DATA / "graph_llm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rec["answers"], ensure_ascii=False, indent=1))


def GR_summaries():
    return [c["сводка"] for c in OUT["communities"]["сводки"]]


def save():
    json.dump(OUT, open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    ALL = {"reg": reg, "onegin": onegin, "chain": chain, "communities": communities, "cost": cost, "answers": answers}
    for arg in sys.argv[1:]:
        ALL[arg](); save()

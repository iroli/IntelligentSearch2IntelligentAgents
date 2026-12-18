"""Дополнения практикума 3 по темам курса, которые не входят в основной поиск hp_search.py.

Знания (лекции 2–4):
  rule_siblings()        правило вывода как SPARQL CONSTRUCT: общий родитель → брат или сестра; сверка с вики;
  extract_from_text()    извлечение утверждений из текста шаблонами; точность и полнота по графу;
  explain_inconsistency() объяснение противоречия машиной Pellet (команда explain).
Поиск (лекции 5–8, лекция о GraphRAG):
  tfidf(q)               TF-IDF с косинусом (лекция 5);
  ann_benchmark()        FAISS: точный поиск, HNSW, IVF; полнота приближённого поиска и время (лекция 6);
  rerank(q)              переранжирование перекрёстным кодировщиком mmarco-mMiniLMv2 (лекции 7–8);
  communities(), global_search(q)  сообщества персонажей по общим главам и глобальный поиск по их сводкам (GraphRAG);
  ppr(q)                 персонализированный PageRank от сущностей вопроса (HippoRAG).
"""
import collections
import json
import os
import pathlib
import re
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import hp_search as S  # noqa: E402

ROOT, DATA, ONT = S.ROOT, S.DATA, S.ONT
_cache = {}


# ------------------------------------------------------------------ знания

def rule_siblings():
    """Правило Хорна родитель(x, p) ∧ родитель(y, p) ∧ x ≠ y → брат_или_сестра(x, y) как запрос CONSTRUCT."""
    g = S.graph()
    q = f"""PREFIX hp: <{S.HPNS}>
    CONSTRUCT {{ ?x hp:брат_или_сестра ?y }} WHERE {{ ?x hp:родитель ?p . ?y hp:родитель ?p . FILTER(?x != ?y) }}"""
    derived = {(str(s), str(o)) for s, _, o in g.query(q)}
    from rdflib import URIRef
    stated = set()
    for a, b in g.subject_objects(URIRef(S.HPNS + "брат_или_сестра")):
        stated |= {(str(a), str(b)), (str(b), str(a))}
    return {"выведено_правилом": len(derived), "записано_в_вики": len(stated), "совпало": len(derived & stated),
            "только_правило": sorted((S._label(a), S._label(b)) for a, b in derived - stated)[:8],
            "только_вики": sorted((S._label(a), S._label(b)) for a, b in stated - derived)[:8]}


HOUSES = ["Гриффиндор", "Слизерин", "Когтевран", "Пуффендуй"]


def extract_from_text():
    """Извлечение утверждения «X учился на факультете Y» из текста статьи о X шаблонами; сверка с графом."""
    st = S._load()
    g = S.graph()
    gold = {}
    for x, h in S.sparql("SELECT ?x ?h WHERE { ?x hp:учился_на_факультете ?h }", limit=5000):
        gold[x] = h
    house_re = re.compile(r"(?:учил(?:ся|ась)|поступил[аи]?|распределен[аоы]?|попал[аи]?|студент(?:ом|кой)?|выпускни(?:к|ца))"
                          r"[^.]{0,60}?(Гриффиндор|Слизерин|Когтевран|Пуффендуй)", re.I)
    found = {}
    for i, p in enumerate(st["passages"]):
        e = st["entities"].get(p["source"])
        if not e or e["type"] != "Персонаж" or e["title"] in found:
            continue
        m = house_re.search(p["text"])
        if m:
            found[e["title"]] = m.group(1).capitalize()
    tp = sum(1 for x, h in found.items() if gold.get(x) == h)
    fp = [(x, h, gold.get(x)) for x, h in found.items() if x in gold and gold[x] != h]
    new = [(x, h) for x, h in found.items() if x not in gold]
    return {"извлечено": len(found), "есть_в_графе": sum(1 for x in found if x in gold), "совпало": tp,
            "точность": round(tp / max(1, sum(1 for x in found if x in gold)), 3),
            "полнота": round(tp / max(1, len(gold)), 3), "расхождения": fp[:6], "новые_факты": new[:8], "новых": len(new)}


def explain_inconsistency(extra_triples):
    """Добавить тройки к графу и спросить у Pellet объяснение противоречия (pellet explain --inconsistent)."""
    import glob
    import tempfile
    from rdflib import Graph
    g = Graph().parse(ONT / "hp.ttl")
    g += Graph().parse(DATA / "hp_graph.ttl")
    for t in extra_triples:
        g.add(t)
    tmp = pathlib.Path(tempfile.mkdtemp()) / "explain.nt"
    g.serialize(tmp, format="nt", encoding="utf-8")
    import owlready2
    jars = ":".join(glob.glob(os.path.join(os.path.dirname(owlready2.__file__), "pellet", "*.jar")))
    r = subprocess.run(["java", "-Xmx2000M", "-cp", jars, "pellet.Pellet", "explain", "--inconsistent", str(tmp)],
                       capture_output=True, text=True, timeout=600)
    out = r.stdout
    return out[out.find("Explanation"):] if "Explanation" in out else out[-1500:]


# ------------------------------------------------------------------ поиск

def tfidf(query, k=S.DEPTH):
    return [pid for pid, _ in S._load()["index"].tfidf(query, k)]


def _emb():
    m = S._model()
    return m[1] if m else None


def ann_benchmark(n_queries=100, k=10):
    """Точный поиск против HNSW и IVF на векторах фрагментов: полнота в первых k и время запроса."""
    import numpy as np
    import faiss
    emb = _emb()
    if emb is None:
        return {"ошибка": "нет векторов"}
    x = np.ascontiguousarray(emb.astype("float32"))
    rng = np.random.default_rng(0)
    qs = x[rng.choice(len(x), n_queries, replace=False)] + rng.normal(0, 0.02, (n_queries, x.shape[1])).astype("float32")
    faiss.normalize_L2(qs)
    flat = faiss.IndexFlatIP(x.shape[1]); flat.add(x)
    t = time.time(); _, exact = flat.search(qs, k); t_flat = (time.time() - t) / n_queries
    out = {"фрагментов": len(x), "размерность": x.shape[1], "точный": {"мс": round(t_flat * 1000, 3), f"R@{k}": 1.0}}
    hnsw = faiss.IndexHNSWFlat(x.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    t = time.time(); hnsw.add(x); build = time.time() - t
    for ef in (16, 64):
        hnsw.hnsw.efSearch = ef
        t = time.time(); _, got = hnsw.search(qs, k); tq = (time.time() - t) / n_queries
        rec = np.mean([len(set(a) & set(b)) / k for a, b in zip(exact, got)])
        out[f"HNSW M=32 ef={ef}"] = {"мс": round(tq * 1000, 3), f"R@{k}": round(float(rec), 3), "построение_с": round(build, 1)}
    quant = faiss.IndexFlatIP(x.shape[1])
    ivf = faiss.IndexIVFFlat(quant, x.shape[1], 64, faiss.METRIC_INNER_PRODUCT)
    ivf.train(x); ivf.add(x)
    for nprobe in (1, 8):
        ivf.nprobe = nprobe
        t = time.time(); _, got = ivf.search(qs, k); tq = (time.time() - t) / n_queries
        rec = np.mean([len(set(a) & set(b)) / k for a, b in zip(exact, got)])
        out[f"IVF 64 списка nprobe={nprobe}"] = {"мс": round(tq * 1000, 3), f"R@{k}": round(float(rec), 3)}
    return out


def _cross():
    if "cross" not in _cache:
        try:
            from sentence_transformers import CrossEncoder
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            _cache["cross"] = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", device="cpu")
        except Exception as e:
            _cache["cross"] = None
            _cache["cross_error"] = str(e)
    return _cache["cross"]


def rerank(query, k=S.DEPTH, depth=20):
    """Второй этап: первые depth фрагментов гибрида переупорядочивает перекрёстный кодировщик пары «вопрос — фрагмент»."""
    cand = S.ranked(query, "hybrid", depth)
    m = _cross()
    if not m:
        return cand[:k]
    st = S._load()
    scores = m.predict([(query, st["by_pid"][p]["title"] + ". " + st["by_pid"][p]["text"][:1200]) for p in cand])
    order = [p for _, p in sorted(zip(scores, cand), key=lambda t: -t[0])]
    return order[:k]


def _cooc_graph():
    """Граф персонажей: ребро — общие главы, вес — их число."""
    if "cooc" in _cache:
        return _cache["cooc"]
    import networkx as nx
    st = S._load()
    G = nx.Graph()
    for c in st["chapters"]:
        people = [x for x in c["cast"] if st["entities"][x]["type"] in ("Персонаж", "Животное")]
        for i, a in enumerate(people):
            for b in people[i + 1:]:
                w = G[a][b]["weight"] + 1 if G.has_edge(a, b) else 1
                G.add_edge(a, b, weight=w)
    _cache["cooc"] = G
    return G


def communities(min_size=4, seed=7):
    """Сообщества Лувена на графе общих глав и сводки: главные участники, романы, главы, где сообщество в сборе."""
    if "comms" in _cache:
        return _cache["comms"]
    import networkx as nx
    from networkx.algorithms.community import louvain_communities, modularity
    st = S._load()
    G = _cooc_graph()
    H = nx.Graph([(a, b, d) for a, b, d in G.edges(data=True) if d["weight"] >= 2])
    comms = [c for c in louvain_communities(H, weight="weight", seed=seed) if len(c) >= min_size]
    out = []
    for n, c in enumerate(sorted(comms, key=len, reverse=True)):
        deg = sorted(c, key=lambda x: -H.degree(x, weight="weight"))
        chap = collections.Counter()
        for ch in st["chapters"]:
            k = len(set(ch["cast"]) & c)
            if k >= 3:
                chap[ch["id"]] = k
        books = collections.Counter(st["books"][int(x.split("_")[1]) - 1]["abbr"] for x in chap)
        top_ch = [st["chapter_by_id"][x]["title"] for x, _ in chap.most_common(4)]
        names = [st["entities"][x]["title"] for x in deg[:8]]
        summary = (f"Сообщество {n + 1}: {len(c)} персонажей. Ядро: {', '.join(names)}. "
                   f"Вместе действуют в романах {', '.join(f'{b} ({k})' for b, k in books.most_common())}. "
                   f"Главы, где собирается сообщество: {'; '.join(top_ch)}.")
        out.append({"id": n + 1, "размер": len(c), "ядро": names, "члены": sorted(c), "главы": [x for x, _ in chap.most_common(12)],
                    "сводка": summary})
    q = modularity(H, [set(x["члены"]) for x in out] + [set(H) - set().union(*[set(x["члены"]) for x in out])], weight="weight")
    _cache["comms"] = out
    _cache["modularity"] = round(q, 3)
    return out


def global_search(query, k=3):
    """Глобальный поиск GraphRAG: вопрос ко всему корпусу сопоставляется со сводками сообществ, а не с фрагментами."""
    from search_bm25 import Index
    cs = communities()
    idx = Index([{"text": c["сводка"] + " " + " ".join(S._load()["entities"][m]["title"] for m in c["члены"])} for c in cs],
                S._load()["pipe"], ids=[str(c["id"]) for c in cs])
    hits = idx.bm25(query, k) or [(str(c["id"]), 0.0) for c in cs[:k]]
    by = {str(c["id"]): c for c in cs}
    return [by[i]["сводка"] for i, _ in hits]


def _entity_graph():
    """Граф сущностей для PageRank: связи онтологии и общие главы персонажей."""
    if "eg" in _cache:
        return _cache["eg"]
    import networkx as nx
    from rdflib import URIRef
    G = nx.Graph()
    g = S.graph()
    for s, p, o in g:
        name = str(p).split("#")[-1]
        if str(p).startswith(S.HPNS) and name not in S.STRUCTURAL and name not in S.HUB and isinstance(o, URIRef) and str(o).startswith(S.HPNS) \
                and isinstance(s, URIRef) and str(s).startswith(S.HPNS):
            G.add_edge(str(s).split("#")[-1], str(o).split("#")[-1], weight=2.0)
    for a, b, d in _cooc_graph().edges(data=True):
        G.add_edge(a, b, weight=G[a][b]["weight"] + 0.2 * d["weight"] if G.has_edge(a, b) else 0.2 * d["weight"])
    _cache["eg"] = G
    return G


def ppr(query, k=S.DEPTH):
    """Персонализированный PageRank от сущностей вопроса; фрагмент получает сумму рангов сущностей, на которые ссылается."""
    import networkx as nx
    st = S._load()
    seeds = S.link_entities(query)
    if not seeds:
        return []
    G = _entity_graph().copy()
    G.add_nodes_from(seeds)                              # сущность без связей в графе (заклинание) тоже служит началом обхода
    pr = nx.pagerank(G, personalization={e: 1.0 for e in seeds}, weight="weight", max_iter=50)
    bm = {pid: s for pid, s in st["index"].bm25(query, 2000)}
    score = collections.defaultdict(float)
    for p in st["passages"]:
        s = pr.get(p["source"], 0.0) * 2 + sum(pr.get(x, 0.0) for x in p["links"])
        if s:
            score[p["id"]] = s
    return sorted(score, key=lambda pid: (-score[pid], -bm.get(pid, 0.0)))[:k]

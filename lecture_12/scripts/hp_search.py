"""Поиск по корпусу практикума 3: четыре канала и граф знаний.

Каналы (лекции 5–8):
  words  — BM25F по названию и тексту фрагмента (конвейер лекции 5: токены, стоп-слова, стемминг Snowball);
  vector — косинус векторов BAAI/bge-m3 (лекция 6); векторы фрагментов посчитаны заранее scripts/embed.py;
  graph  — сущности, распознанные в вопросе, их статьи и фрагменты со ссылками на них (лекция 7);
  hybrid — слияние каналов по обратным рангам, RRF, k = 60 (лекция 8).
Граф знаний: онтология, утверждённые факты и выведенные Pellet тройки (data/hp_inferred.ttl).

    import hp_search as S
    S.search("кто подарил Гарри мантию-невидимку", mode="hybrid", k=5)
    S.entity("Гарри_Поттер"); S.path("Драко_Малфой", "Северус_Снегг"); S.chapter(3, 9)
"""
import collections
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from search_bm25 import Index, Pipeline  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ONT = ROOT / "ontology"
HPNS = "http://kurs.vmk.msu/hp#"
K_RRF = 60
DEPTH = 50
HUB = {"вид", "статус_крови", "пол"}         # связи «со всеми»: путь через них ничего не объясняет
STRUCTURAL = {"действует_в", "упоминается_в", "появляется_в", "действует_в_романе", "глава_романа", "источник", "правка"}

_state = {}
TITLE_WORDS = {"мистер", "миссис", "мисс", "профессор", "мадам", "сэр", "лорд", "леди", "директор", "министр", "доктор", "тётя", "дядя"}


def _load():
    if _state:
        return _state
    passages = [json.loads(line) for line in open(DATA / "passages.jsonl", encoding="utf-8")]
    entities = json.loads((DATA / "entities.json").read_text(encoding="utf-8"))
    chapters = json.loads((DATA / "chapters.json").read_text(encoding="utf-8"))
    books = json.loads((DATA / "books.json").read_text(encoding="utf-8"))
    pipe = Pipeline(stop=True, stem=True)
    # название входит в текст дважды: так оно весит больше, а поиск идёт по спискам вхождений одного поля
    index = Index([{"text": f"{p['title']} {p['title']} {p['text']}"} for p in passages], pipe,
                  ids=[p["id"] for p in passages])
    # распознавание сущностей: основы слов имени и синонимов -> сущность
    names = collections.defaultdict(set)
    import re
    first = collections.Counter(e["title"].split()[0] for e in entities if e["type"] == "Персонаж" and len(e["title"].split()) > 1)
    for e in entities:
        extra = []
        f = e["fields"].get("Формула", "")
        if f:                                            # формула заклинания: «Экспеллиармус»
            extra.append(re.sub(r"[\'\"«»]", "", f).strip())
        if e["type"] == "Персонаж" and e["link_count"] >= 30 and len(e["title"].split()) > 1 and first[e["title"].split()[0]] == 1:
            extra.append(e["title"].split()[0])          # имя главного персонажа без фамилии: «Гарри»
        for n in [e["title"]] + e["aliases"] + extra:
            if len(n.split()) == 1 and n.lower() in TITLE_WORDS:   # обращение без имени не называет сущность
                continue
            key = tuple(pipe(n))
            if key and (len(key) > 1 or len(n) >= 3):
                names[key].add(e["id"])
    _state.update(passages=passages, by_pid={p["id"]: p for p in passages}, entities={e["id"]: e for e in entities},
                  chapters=chapters, chapter_by_id={c["id"]: c for c in chapters}, books=books, pipe=pipe, index=index,
                  names=names, by_source=collections.defaultdict(list), by_link=collections.defaultdict(list))
    for i, p in enumerate(passages):
        _state["by_source"][p["source"]].append(i)
        for x in p["links"]:
            _state["by_link"][x].append(i)
    return _state


def graph():
    """Граф rdflib: онтология, факты, выведенные тройки. Загружается при первом обращении."""
    st = _load()
    if "graph" not in st:
        from rdflib import Graph
        g = Graph()
        for f in (ONT / "hp.ttl", DATA / "hp_graph.ttl", DATA / "hp_inferred.ttl"):
            if f.exists():
                g.parse(f)
        st["graph"] = g
    return st["graph"]


# ------------------------------------------------------------------ каналы

def link_entities(query, limit=5):
    """Сущности, имена которых целиком входят в вопрос; более длинные имена важнее, частые в главах — тоже."""
    st = _load()
    q = st["pipe"](query)
    found = {}
    for n in range(min(6, len(q)), 0, -1):
        for i in range(len(q) - n + 1):
            key = tuple(q[i:i + n])
            for eid in st["names"].get(key, ()):
                found[eid] = max(found.get(eid, 0), n + st["entities"][eid]["link_count"] / 1000)
    best = sorted(found, key=lambda e: -found[e])
    # однословные общие понятия («заклинание») учитываются, только если ничего конкретнее не найдено
    specific = [e for e in best if not (st["entities"][e]["type"] == "Понятие" and len(st["pipe"](st["entities"][e]["title"])) == 1)]
    best = specific or best
    # имя из одного слова отбрасывается, если оно входит в найденное более длинное имя
    out = []
    for e in best:
        words = set(st["pipe"](st["entities"][e]["title"]))
        if any(words < set(st["pipe"](st["entities"][o]["title"])) for o in out):
            continue
        out.append(e)
    return out[:limit]


def words(query, k=DEPTH):
    return [pid for pid, _ in _load()["index"].bm25(query, k)]


def _model():
    st = _load()
    if "model" not in st:
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
            emb = np.load(DATA / "emb_bge_m3.npy").astype("float32")
            ids = json.loads((DATA / "emb_ids.json").read_text(encoding="utf-8"))
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            st["model"] = (SentenceTransformer("BAAI/bge-m3", device="cpu"), emb, ids)
        except Exception as error:                       # нет векторов или модели: канал отключён
            st["model"] = None
            st["model_error"] = str(error)
    return st["model"]


def vector(query, k=DEPTH):
    m = _model()
    if not m:
        return []
    model, emb, ids = m
    import numpy as np
    q = model.encode([query], normalize_embeddings=True)[0].astype("float32")
    scores = emb @ q
    top = np.argsort(-scores)[:k]
    return [ids[i] for i in top]


def graph_channel(query, k=DEPTH):
    """Фрагменты статей распознанных сущностей, затем фрагменты со ссылками на них; внутри — по BM25."""
    st = _load()
    ents = link_entities(query)
    if not ents:
        return []
    bm = {pid: s for pid, s in st["index"].bm25(query, 2000)}
    score = collections.defaultdict(float)
    for rank, e in enumerate(ents):
        w = 1.0 / (rank + 1)
        for i in st["by_source"].get(e, []):
            score[st["passages"][i]["id"]] += 2.0 * w
        for i in st["by_link"].get(e, []):
            score[st["passages"][i]["id"]] += 1.0 * w
    return sorted(score, key=lambda pid: (-score[pid], -bm.get(pid, 0.0), pid))[:k]


def rrf(lists, k=K_RRF, depth=DEPTH):
    sc, best = collections.defaultdict(float), {}
    for lst in lists.values():
        for r, d in enumerate(lst[:depth], 1):
            sc[d] += 1.0 / (k + r)
            best[d] = min(best.get(d, r), r)
    return sorted(sc, key=lambda d: (-sc[d], best[d], d))


def ranked(query, mode="hybrid", k=10):
    """Номера фрагментов по убыванию; mode: words, vector, graph, hybrid."""
    if mode == "words":
        return words(query, k)
    if mode == "vector":
        return vector(query, k)
    if mode == "graph":
        return graph_channel(query, k)
    lists = {"words": words(query), "graph": graph_channel(query)}
    v = vector(query)
    if v:
        lists["vector"] = v
    return rrf(lists)[:k]


def search(query, mode="hybrid", k=5):
    st = _load()
    out = []
    for pid in ranked(query, mode, k):
        p = st["by_pid"][pid]
        out.append({"фрагмент": pid, "заголовок": p["title"], "раздел": p["section"], "текст": p["text"],
                    "источник": p["url"]})
    return out


# ------------------------------------------------------------------ граф

def _label(uri):
    g = graph()
    from rdflib import URIRef
    from rdflib.namespace import RDFS
    lab = g.value(URIRef(uri), RDFS.label)
    return str(lab) if lab else uri.split("#")[-1]


def entity(eid, max_facts=60):
    """Факты о сущности: класс, свойства с подписями, главы появления, источник; с учётом выведенных троек."""
    from rdflib import URIRef
    from rdflib.namespace import RDF, RDFS, SKOS
    st = _load()
    e = st["entities"].get(eid)
    if not e:
        return None
    g, s = graph(), URIRef(HPNS + eid)
    facts = collections.defaultdict(list)
    for p, o in g.predicate_objects(s):
        name = str(p).split("#")[-1]
        if name in STRUCTURAL or p in (RDFS.label, SKOS.altLabel):
            continue
        if p == RDF.type:
            facts["класс"].append(str(o).split("#")[-1])
        elif str(o).startswith(HPNS):
            facts[name].append(_label(str(o)))
        else:
            facts[name].append(str(o))
    for p, s2 in g.subject_predicates(s):
        name = str(p).split("#")[-1]
        if name in STRUCTURAL or str(p).startswith(str(RDF)):
            continue
        facts["← " + name].append(_label(str(s2)))
    chap = st["chapter_by_id"]
    acts = [f"{st['books'][int(c.split('_')[1]) - 1]['abbr']} {int(c.split('_')[2])}. {chap[c]['title']}" for c in e["appears_in"]]
    out = {"сущность": eid, "название": e["title"], "синонимы": e["aliases"][:8], "тип": e["type"],
           "факты": {k: sorted(set(v))[:15] for k, v in list(facts.items())[:max_facts]},
           "действует_в_главах": len(e["appears_in"]), "первая_глава": acts[0] if acts else None,
           "упоминается_в_главах": len(e["mentioned_in"]), "источник": e["url"]}
    return out


def path(a, b, max_len=4, inferred=True, exclude=()):
    """Кратчайшая цепочка связей между сущностями по свойствам онтологии (без связей с главами)."""
    from rdflib import URIRef
    if inferred:
        g = graph()
    else:                                                # только утверждённые факты, без выводов Pellet
        st = _load()
        if "asserted" not in st:
            from rdflib import Graph
            st["asserted"] = Graph().parse(DATA / "hp_graph.ttl")
        g = st["asserted"]
    start, goal = URIRef(HPNS + a), URIRef(HPNS + b)
    adj = collections.defaultdict(list)
    for s, p, o in g:
        name = str(p).split("#")[-1]
        if str(p).startswith(HPNS) and name not in STRUCTURAL and name not in HUB and name not in exclude and isinstance(o, URIRef) and str(o).startswith(HPNS):
            adj[s].append((name, o, "→"))
            adj[o].append((name, s, "←"))
    prev, frontier = {start: None}, [start]
    for _ in range(max_len):
        nxt = []
        for u in frontier:
            for name, v, d in adj[u]:
                if v not in prev:
                    prev[v] = (u, name, d)
                    nxt.append(v)
        if goal in prev:
            break
        frontier = nxt
    if goal not in prev:
        return None
    steps, v = [], goal
    while prev[v]:
        u, name, d = prev[v]
        steps.append((_label(str(u)), name if d == "→" else name + " (обратно)", _label(str(v))))
        v = u
    return list(reversed(steps))


def chapter(book, number):
    st = _load()
    cid = f"Глава_{int(book)}_{int(number):02d}"
    c = st["chapter_by_id"].get(cid)
    if not c:
        return None
    ent = st["entities"]
    return {"глава": cid, "роман": st["books"][int(book) - 1]["title"], "номер": c["number"], "название": c["title"],
            "действующие_лица": [ent[x]["title"] for x in c["cast"]], "упоминаются": [ent[x]["title"] for x in c["mentioned"]],
            "фрагменты": [st["passages"][i]["id"] for i in st["by_source"].get(cid, [])], "источник": c["url"]}


def sparql(query, limit=50):
    g = graph()
    q = query if "PREFIX hp:" in query else f"PREFIX hp: <{HPNS}>\nPREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n" + query
    rows = []
    for row in g.query(q):
        rows.append([(_label(str(x)) if str(x).startswith(HPNS) else str(x)) if x is not None else None for x in row])
        if len(rows) >= limit:
            break
    return rows

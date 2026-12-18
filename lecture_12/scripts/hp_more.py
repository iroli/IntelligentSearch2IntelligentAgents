"""Оценка нарезки, ответа и пути (лекция 7 и лекция о GraphRAG) без языковой модели.

  chunking_compare()  четыре нарезки текста: абзацы (основная), окна по 100 слов, окна 100 с перекрытием 50,
                      «малый к большому» (поиск по предложениям, в контекст — абзац-родитель);
                      ответ в первых пяти кусках и объём контекста на 170 вопросах;
  em_f1()             точное совпадение (EM) и F-мера по токенам ответа, извлечённого правилом из текста и из графа;
  path_recall()       полнота пути на связях длины 2 (общий родитель, дедушка или бабушка): находит ли find_path
                      промежуточную вершину и поднимает ли графовый канал фрагменты всех вершин пути.
"""
import collections
import json
import pathlib
import random
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import hp_search as S  # noqa: E402
from search_bm25 import Index  # noqa: E402

DATA = S.DATA
HOUSES = ["Гриффиндор", "Слизерин", "Когтевран", "Пуффендуй"]


def questions():
    return [json.loads(x) for x in open(DATA / "eval_questions.jsonl", encoding="utf-8")]


def stems(t):
    return set(S._load()["pipe"](t))


def _documents():
    """Текст каждого источника — склейка его фрагментов по порядку."""
    docs = collections.OrderedDict()
    for p in S._load()["passages"]:
        docs.setdefault(p["source"], {"title": p["title"], "paras": []})["paras"].append(p["text"])
    return docs


def _chunks(strategy):
    out = []
    for src, d in _documents().items():
        words = " ".join(d["paras"]).split()
        if strategy == "абзацы":
            out += [(src, d["title"], t, t) for t in d["paras"]]
        elif strategy in ("окно 100", "окно 100/50"):
            step = 100 if strategy == "окно 100" else 50
            for i in range(0, max(1, len(words) - 20), step):
                t = " ".join(words[i:i + 100])
                out.append((src, d["title"], t, t))
        elif strategy == "предложения→абзац":
            for para in d["paras"]:
                for sent in re.split(r"(?<=[.!?…])\s+", para):
                    if len(sent.split()) >= 4:
                        out.append((src, d["title"], sent, para))     # ищем по предложению, отдаём абзац
    return out


def chunking_compare(k=5):
    qs = questions()
    res = {}
    for strategy in ("абзацы", "окно 100", "окно 100/50", "предложения→абзац"):
        ch = _chunks(strategy)
        idx = Index([{"text": f"{c[1]} {c[1]} {c[2]}"} for c in ch], S._load()["pipe"], ids=[str(i) for i in range(len(ch))])
        hit, words = 0, 0
        for q in qs:
            seen, ctx = set(), []
            for i, _ in idx.bm25(q["question"], 60):
                parent = ch[int(i)][3]
                if parent not in seen:
                    seen.add(parent)
                    ctx.append(parent)
                if len(ctx) == k:
                    break
            text = " ".join(ctx)
            words += len(text.split())
            hit += all(stems(a) <= stems(text) for a in q["answer"])
        res[strategy] = {"кусков": len(ch), f"ответ_в_контексте@{k}": round(hit / len(qs), 3),
                         "слов_в_контексте": round(words / len(qs))}
    return res


# ------------------------------------------------------------------ EM и F-мера

def _norm(t):
    return [w for w in S._load()["pipe"](t)]


def f1(pred, gold):
    p, g = _norm(pred), _norm(gold)
    common = sum((collections.Counter(p) & collections.Counter(g)).values())
    if not p or not g or not common:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def _extract_from_text(q, top):
    """Ответ правилом из найденных фрагментов: тип ответа задаёт шаблон вопроса."""
    st = S._load()
    subj = q["entity"]
    text = " ".join(st["by_pid"][p]["text"] for p in top[:3])
    links = [x for p in top[:3] for x in st["by_pid"][p]["links"]]
    ents = [st["entities"][x] for x in links if x in st["entities"] and st["entities"][x]["title"] != subj]
    t = q["template"]
    if t == "факультет":
        m = re.search("|".join(HOUSES), text)
        return m.group(0) if m else ""
    if t == "родители":
        return " и ".join(dict.fromkeys(e["title"] for e in ents if e["type"] == "Персонаж"))[:80] if ents else ""
    if t == "место":
        return next((e["title"] for e in ents if e["type"] in ("Место", "Здание", "Помещение")), "")
    if t == "организация":
        return next((e["title"] for e in ents if e["type"] in ("Организация", "Команда", "Школа")), "")
    if t == "заклинание":
        return next((st["by_pid"][p]["title"] for p in top if st["entities"].get(st["by_pid"][p]["source"], {}).get("type") == "Заклинание"), "")
    if t == "первая глава":
        return next((st["chapter_by_id"][st["by_pid"][p]["source"]]["title"] for p in top if st["by_pid"][p]["source"] in st["chapter_by_id"]), "")
    return ""


def _extract_from_graph(q):
    st = S._load()
    eid = next((e["id"] for e in st["entities"].values() if e["title"] == q["entity"]), None)
    if not eid:
        return ""
    ent = S.entity(eid)
    f = ent["факты"]
    t = q["template"]
    if t == "факультет":
        return ", ".join(f.get("учился_на_факультете", []))
    if t == "родители":
        return " и ".join(f.get("родитель", []))
    if t == "место":
        return ", ".join(f.get("находится_в", []))
    if t == "организация":
        return ", ".join(f.get("член_организации", []))
    if t == "заклинание":
        return ent["название"]
    if t == "первая глава":
        return re.sub(r"^\S+ \d+\. ", "", ent.get("первая_глава") or "")
    return ""


def em_f1():
    qs = questions()
    out = collections.defaultdict(lambda: {"текст_EM": 0.0, "текст_F1": 0.0, "граф_EM": 0.0, "граф_F1": 0.0, "n": 0})
    for q in qs:
        gold = " и ".join(q["answer"])
        pt = _extract_from_text(q, S.ranked(q["question"], "hybrid", 5))
        pg = _extract_from_graph(q)
        for name, pred in (("текст", pt), ("граф", pg)):
            em = float(set(_norm(gold)) == set(_norm(pred)))
            # для множественных ответов графа (несколько организаций) EM засчитывается, если ответ входит в найденное
            if name == "граф" and q["template"] == "организация":
                em = float(set(_norm(gold)) <= set(_norm(pred)))
            for t in ("все", q["template"]):
                out[t][name + "_EM"] += em
                out[t][name + "_F1"] += f1(pred, gold)
        for t in ("все", q["template"]):
            out[t]["n"] += 1
    return {t: {k: (round(v / d["n"], 3) if k != "n" else v) for k, v in d.items()} for t, d in out.items()}


# ------------------------------------------------------------------ полнота пути

def path_recall(n=40, seed=5):
    """Связи длины 2: X и Y — дети одного родителя P; X — внук G через родителя P. Путь найден, если find_path
    вернул цепочку длины не больше 2 через P; полнота пути канала графа — доля вершин {X, P, Y}, фрагменты которых
    есть в первых десяти результатах графового канала на вопрос «как связаны X и Y»."""
    st = S._load()
    par = collections.defaultdict(set)
    for x, p in S.sparql("SELECT ?x ?p WHERE { ?x hp:родитель ?p }", limit=5000):
        par[x].add(p)
    by_label = {e["title"]: e["id"] for e in st["entities"].values()}
    cases = []
    kids = collections.defaultdict(set)
    for x, ps in par.items():
        for p in ps:
            kids[p].add(x)
    for p, ks in kids.items():
        ks = sorted(ks)
        for i in range(len(ks) - 1):
            cases.append(("брат или сестра", ks[i], p, ks[i + 1]))
    for x, ps in par.items():
        for p in ps:
            for g in par.get(p, ()):
                cases.append(("дедушка или бабушка", x, p, g))
    random.Random(seed).shuffle(cases)
    cases = cases[:n]
    found_mid, short, node_cov, direct = 0, 0, 0.0, 0
    rows = []
    for kind, x, p, y in cases:
        direct += len(S.path(by_label[x], by_label[y], max_len=3) or []) == 1     # с выводом: прямая связь
        path = S.path(by_label[x], by_label[y], max_len=3, inferred=False,
                      exclude={"брат_или_сестра", "дед_или_бабушка_в_вики"}) or []    # без прямых связей родства из вики
        nodes = {a for a, _, _ in path} | {c for _, _, c in path}
        found_mid += p in nodes
        short += 0 < len(path) <= 2
        top = S.ranked(f"Как связаны {x} и {y}?", "graph", 10)
        srcs = {st["by_pid"][t]["source"] for t in top} | {l for t in top for l in st["by_pid"][t]["links"]}
        cov = sum(by_label[v] in srcs for v in (x, p, y)) / 3
        node_cov += cov
        rows.append((kind, x, p, y, len(path), p in nodes, round(cov, 2)))
    k = len(cases)
    return {"связей": k, "с_выводом_прямая_связь": round(direct / k, 3), "путь_через_промежуточную_вершину": round(found_mid / k, 3), "путь_длины_не_больше_2": round(short / k, 3),
            "полнота_пути_канала_графа": round(node_cov / k, 3), "примеры": rows[:6]}

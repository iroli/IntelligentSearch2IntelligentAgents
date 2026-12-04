#!/usr/bin/env python3
"""Агент лекции 8: гибридный поиск как инструмент, проверка утверждений запросами SPARQL и исправление ответа.

Продолжение агента практикума 2 (цикл agent_core.run_agent) для материала лекций 8 и 9.
Инструменты (описания в формате вызова функций, параметры в JSON Schema, в описании измеренное качество):
  hybrid_search   слияние по стандартизованным оценкам BM25F, BGE-M3 и графа, у строфы места в каждом канале;
  search_words, search_vectors, graph_search   каналы по отдельности, качество по типам запросов;
  get_stanza      текст строфы;
  journal_check   нарушения пунктов 6.1, 6.2, 6.5, 6.6 положения по журналу рецензий, запросы SPARQL;
  sparql_query    запрос SPARQL к графу «Онегина» и журналу, только SELECT и ASK.
Проверка ответа приложением: номера строф и записей в квадратных скобках сверяются с результатами инструментов,
утверждения о связях героев и о готовности статей проверяются запросами (scripts/claims8.py).
Исправление: если проверка отклонила ответ, приложение возвращает модели замечания со свидетелем и просит
исправить ответ, не больше двух раз. Это простейшая форма схемы Reflexion [Shinn и др. 2023].

Модель по умолчанию: заглушка. План вызовов и тексты ответов записаны заранее, инструменты и проверка работают
по-настоящему. Ключ --llm берёт модель практикума 2 (practice_2/agent/llm_p2.py, ключ в practice_2/agent/.env) и тратит токены.

Запуск: python3 scripts/agent_l8.py            сценарии на заглушке → runs/agent_l8_заглушка.txt, data/agent_l8_numbers.json
        python3 scripts/agent_l8.py errors     ошибки инструментов → data/tool_errors.json
        python3 scripts/agent_l8.py --llm ...  те же сценарии с моделью практикума 2
"""
import contextlib, csv, io, json, os, pathlib, re, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
sys.path.insert(0, str(HERE))
import claims8  # noqa: E402
from fusion8 import Corpus  # noqa: E402
from extra8 import fuse_scores  # noqa: E402

AGENTS_MD = ROOT / "AGENTS_l8.md"
ROWS = list(csv.DictReader(open(DATA / "onegin_stanzas.csv", encoding="utf-8")))
TEXT = {r["id"]: r["текст"].replace(" / ", "\n") for r in ROWS}
FIRST = {r["id"]: r["название"] for r in ROWS}
STANZA = re.compile(r"\d\.(?:[IVXLC]+|ПТ|ПО)")
EX = json.load(open(DATA / "extra_numbers.json", encoding="utf-8"))
FU = json.load(open(DATA / "fusion_numbers.json", encoding="utf-8"))

_C = {}


def corpus():
    """Индекс BM25F, векторы BGE-M3 и граф «Онегина» (scripts/fusion8.py)."""
    if not _C:
        with contextlib.redirect_stdout(io.StringIO()):
            c = Corpus("onegin")
        vec = {}
        for kind, fname, key in (("onegin_q", "emb_onegin_q_bgem3.npy", "запрос"), ("qa_q", "emb_qa_bgem3.npy", "вопрос")):
            E = np.load(DATA / fname).astype(np.float32)
            import m3
            for i, t in enumerate(m3.texts_of(kind)):
                vec[t.strip().rstrip("?").lower()] = E[i]
        _C.update({"c": c, "vec": vec, "model": None})
    return _C


def qvector(query):
    """Вектор запроса: готовый для запросов выборок, иначе модель BGE-M3 из локального кэша."""
    C = corpus()
    key = query.strip().rstrip("?").lower()
    if key in C["vec"]:
        return C["vec"][key]
    if C["model"] is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer
        C["model"] = SentenceTransformer("BAAI/bge-m3", device="cpu")
    return C["model"].encode([query], normalize_embeddings=True)[0]


def _channels(query):
    C = corpus(); c = C["c"]
    s = c.E @ qvector(query)
    dense = [(c.ids[i], round(float(s[i]), 4)) for i in np.argsort(-s, kind="stable")[:100]]
    words = c.idx.bm25f(query, k=100)
    res, _ = c.graph.search(query, k=100)
    graph = [(d, round(1 - r / len(res), 4)) for r, d in enumerate(res)]
    return {"BM25F": words, "BGE-M3": dense, "граф": graph}


# ---------------------------------------------------------------- инструменты
def hybrid_search(query: str, k: int = 5):
    if not str(query).strip():
        return {"ошибка": "пустой запрос: передай слова или вопрос"}
    ch = _channels(query)
    order = fuse_scores(ch, "z")[:int(k)]
    pos = {c: {d: i + 1 for i, (d, _) in enumerate(lst)} for c, lst in ch.items()}
    return {"строфы": [{"строфа": d, "первая строка": FIRST[d],
                        "места в каналах": {c: pos[c].get(d) for c in ch}} for d in order],
            "граф нашёл узлы": bool(ch["граф"])}


def search_words(query: str, k: int = 5):
    if not str(query).strip():
        return {"ошибка": "пустой запрос: передай слова или вопрос"}
    return [{"строфа": d, "первая строка": FIRST[d], "оценка": s} for d, s in corpus()["c"].idx.bm25f(query, k=int(k))]


def search_vectors(query: str, k: int = 5):
    if not str(query).strip():
        return {"ошибка": "пустой запрос: передай слова или вопрос"}
    return [{"строфа": d, "первая строка": FIRST[d], "косинус": s} for d, s in _channels(query)["BGE-M3"][:int(k)]]


def graph_search(query: str, k: int = 10):
    res, tr = corpus()["c"].graph.search(query, k=int(k))
    if not res:
        why = ("узлы найдены, строф у них в графе нет" if tr.get("узлы") else "связывание не нашло узлов графа")
        return {"строфы": [], "узлы": tr.get("узлы", []), "пояснение": why + ", канал молчит"}
    return {"узлы": tr.get("узлы", []), "строфы": [{"строфа": s, "первая строка": FIRST[s]} for s in res]}


def get_stanza(stanza_id: str):
    sid = str(stanza_id).strip().strip("[]")
    if sid not in TEXT:
        return {"ошибка": f"строфы {stanza_id} нет: обозначения вида 6.XXVII (глава и римский номер), 3.ПТ, 8.ПО"}
    return {"строфа": sid, "текст": TEXT[sid]}


def journal_check(article: str = ""):
    g = claims8.journal()
    viol = claims8.violations(g)
    names = {code: f"пункт {num} ({code})" for code, (num, _, _) in claims8.RULES.items()}
    sh = lambda x: str(x).split("#")[-1]
    articles = sorted({sh(a) for a in g.subjects(claims8.rdflib.RDF.type, claims8.RV["Статья"])})
    a = str(article).strip().upper().replace("Р", "P")
    if a and a not in articles:
        return {"ошибка": f"статьи {article} нет в журнале: статьи {', '.join(articles)}"}
    pick = [a] if a else articles
    out = {"готовы к решению": [x for x in pick if x not in viol], "нарушения": {}}
    for x in pick:
        for code, rows in viol.get(x, {}).items():
            out["нарушения"].setdefault(x, []).append({"требование": names[code], "свидетели": rows})
    return out


_G = {}


def sparql_query(query: str, limit: int = 20):
    text = str(query).strip()
    head = re.sub(r"(?is)^\s*(PREFIX\s+\S+\s*<[^>]*>\s*)*", "", text)
    if re.match(r"(?i)(INSERT|DELETE|LOAD|CLEAR|DROP|CREATE|COPY|MOVE|ADD|WITH)\b", head):
        return {"ошибка": "запрос изменяет данные: граф и журнал только для чтения, разрешены SELECT и ASK"}
    if not re.match(r"(?i)(SELECT|ASK)\b", head):
        return {"ошибка": f"запрос не распознан: ожидается SELECT или ASK, получено «{head.split()[0] if head else ''}»"}
    if not _G:
        g = claims8.journal()
        for t in claims8.OG.g:
            g.add(t)
        _G["g"] = g
    pre = claims8.PRE_ON + claims8.PRE_RV
    try:
        res = _G["g"].query(pre + text)
    except Exception as e:
        return {"ошибка": f"{type(e).__name__}: {str(e)[:160]}"}
    if res.type == "ASK":
        return {"ответ": bool(res.askAnswer)}
    rows = [{str(v): str(row[v]).split("#")[-1] for v in res.vars if row[v] is not None} for row in res]
    return {"строк": len(rows), "строки": rows[:int(limit)]}


IMPL = {"hybrid_search": hybrid_search, "search_words": search_words, "search_vectors": search_vectors,
        "graph_search": graph_search, "get_stanza": get_stanza, "journal_check": journal_check,
        "sparql_query": sparql_query}


def _q(x):
    return f"{x:.2f}".replace(".", ",")


def _fn(name, description, props, required=()):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(required)}}}


def tools():
    """Описания инструментов с измеренным качеством из data/extra_numbers.json и data/fusion_numbers.json."""
    qt = EX["маршрутизатор"]["onegin"]["качество_по_типам"]
    qa = EX["маршрутизатор"]["qa"]["способы"]
    z = EX["нормировки"]
    q = {"query": {"type": "string", "description": "запрос словами или вопрос"},
         "k": {"type": "integer", "description": "сколько строф вернуть, по умолчанию 5"}}
    return [
        _fn("hybrid_search", "Гибридный поиск по 360 строфам «Евгения Онегина»: слияние стандартизованных оценок "
            f"поиска по словам, векторов BGE-M3 и графа. NDCG@10 {_q(z['onegin']['z'])} на запросах-фразах и "
            f"{_q(z['qa']['z'])} на вопросах. У каждой строфы указаны места в каналах. Начинай с него, если тип запроса "
            "неясен.", q, ["query"]),
        _fn("search_words", "Поиск по словам BM25F по строфам. На точных строках из романа NDCG@10 "
            f"{_q(qt['длинная фраза']['BM25F'])}, на коротких запросах {_q(qt['короткий запрос']['BM25F'])}, "
            f"на вопросах {_q(qa['BM25F'])}: слова вопроса редко стоят в строфе.", q, ["query"]),
        _fn("search_vectors", "Поиск по смыслу BGE-M3 по строфам. Находит перефразировки без общих слов. "
            f"На вопросах NDCG@10 {_q(qa['BGE-M3'])}, на точных строках {_q(qt['длинная фраза']['BGE-M3'])}.",
            q, ["query"]),
        _fn("graph_search", "Поиск по графу знаний «Онегина»: связывание запроса с героями и событиями, обход связей "
            "«привело к» и «ответ на». На запросах о событиях и героях NDCG@10 "
            f"{_q(qt['граф нашёл узел']['граф'])}, на вопросах о фактах {_q(qa['граф'])}. Без связывания молчит.",
            {"query": q["query"], "k": {"type": "integer", "description": "сколько строф, по умолчанию 10"}}, ["query"]),
        _fn("get_stanza", "Полный текст строфы по обозначению вида 6.XXVII (глава и римский номер), 3.ПТ, 8.ПО.",
            {"stanza_id": {"type": "string", "description": "обозначение строфы"}}, ["stanza_id"]),
        _fn("journal_check", "Проверка статей по журналу рецензий запросами SPARQL: пункты 6.1 (не меньше двух "
            "сданных рецензий), 6.2 (рецензент не из организации авторов), 6.5 (ответ авторов на каждую рецензию), "
            "6.6 (рецензия сдана за 21 день). Возвращает готовые статьи и нарушения со свидетелями.",
            {"article": {"type": "string", "description": "статья вида P5, пусто для всех статей"}}),
        _fn("sparql_query", "Запрос SPARQL к графу «Онегина» (префикс :) и к журналу рецензий (префикс rv:). "
            "Только SELECT и ASK, данные только для чтения.",
            {"query": {"type": "string", "description": "запрос SELECT или ASK"},
             "limit": {"type": "integer", "description": "сколько строк вернуть"}}, ["query"]),
    ]


# ---------------------------------------------------------------- проверка ответа приложением
def verify(question, answer, tool_texts):
    body = answer or ""
    cited = list(dict.fromkeys(re.findall(r"\[([^\]]+)\]", body)))
    cited = [x.strip() for c in cited for x in c.split(",")]
    joined = "\n".join(tool_texts)
    missing = [c for c in cited if c and c not in joined]
    claims, refuted = [], []
    if re.search(r"статьи|статей|редколлеги", question, re.I):
        g = claims8.journal(); viol = claims8.violations(g)
        arts = sorted({str(a).split("#")[-1] for a in g.subjects(claims8.rdflib.RDF.type, claims8.RV["Статья"])})
        for c in claims8.parse_answer(body):
            out, wit = claims8.check_reg_claim(c, viol, arts)
            claims.append({**{k: c[k] for k in ("статья", "утверждение") if k in c}, "пункт": c.get("пункт", ""),
                           "исход": out, "свидетели": wit})
            if out.startswith("опровергнуто"):
                w = "; ".join(f"{code}: {rows}" for code, rows in wit.items()) if wit else ""
                refuted.append(f"утверждение «{c['статья']} {c['утверждение']}» опровергнуто журналом ({w})")
    else:
        r = claims8.onegin_claim(question, body)
        if r.get("шаблон"):
            claims.append({k: r.get(k) for k in ("шаблон", "X", "A", "запрос", "в_графе", "исход")})
            if r["исход"] == "опровергнуто":
                refuted.append(f"утверждение «{r.get('A')} — {r['шаблон']} — {r.get('X')}» опровергнуто графом: "
                               f"в графе {', '.join(r.get('в_графе') or [])}")
    notes = ([f"ссылки не встретились в результатах инструментов: {', '.join(missing)}"] if missing else []) + refuted
    return {"итог": "принят" if not notes else "отклонён", "ссылки": cited, "нет в протоколе": missing,
            "утверждения": claims, "замечания": notes}


def run(question, llm, max_steps=8, max_fixes=2, log=print):
    system = AGENTS_MD.read_text(encoding="utf-8")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    tool_texts, attempts, trace = [], [], []
    T = tools()
    for step in range(1, max_steps + 1):
        m = llm(msgs, T)
        msgs.append(m)
        calls = m.get("tool_calls") or []
        if not calls:
            v = verify(question, m.get("content"), tool_texts)
            attempts.append(v)
            trace.append({"шаг": step, "ответ": m.get("content"), "проверка": v["итог"], "замечания": v["замечания"]})
            log(f"[{step}] ответ модели: {m.get('content')}")
            log(f"    проверка: {v['итог']}" + (f", замечания: {' | '.join(v['замечания'])}" if v["замечания"] else ""))
            if v["итог"] == "принят" or len(attempts) > max_fixes:
                break
            msgs.append({"role": "user", "content": "Проверка отклонила ответ. " + " ".join(v["замечания"]) +
                         " Исправь ответ по результатам инструментов."})
            continue
        names = []
        for tc in calls:
            name = tc["function"]["name"]
            args = json.loads(tc["function"]["arguments"] or "{}")
            try:
                result = IMPL[name](**args)
            except Exception as e:                    # ошибка исполнения возвращается модели как результат
                result = {"ошибка": f"{type(e).__name__}: {e}"}
            text = json.dumps(result, ensure_ascii=False)
            tool_texts.append(text)
            names.append(name)
            log(f"[{step}] вызов {name}({json.dumps(args, ensure_ascii=False)})")
            log(f"    <- {text[:150]}{'…' if len(text) > 150 else ''}")
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": text})
        trace.append({"шаг": step, "вызовы": names})
    return msgs, attempts, trace


# ---------------------------------------------------------------- заглушка и сценарии
def scripted(steps):
    """Модель-заглушка: шаги ('call', [(имя, аргументы), ...]) с параллельными вызовами и ('answer', текст)."""
    it = iter(steps)

    def llm(messages, tools):
        st = next(it, None)
        if st is None:
            return {"role": "assistant", "content": "В данных ответа нет."}
        kind, payload = st
        if kind == "answer":
            return {"role": "assistant", "content": payload}
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{len(messages)}_{i}", "type": "function",
             "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}} for i, (n, a) in enumerate(payload)]}
    return llm


SCENARIOS = {
    "секундант": ("Кто был секундантом Онегина?", [
        ("call", [("hybrid_search", {"query": "Кто был секундантом Онегина?", "k": 5})]),
        ("call", [("get_stanza", {"stanza_id": "6.XXVI"}), ("get_stanza", {"stanza_id": "6.XXVII"})]),
        ("answer", "Секундантом Онегина был Зарецкий [6.XXVI]."),
        ("answer", "Секундантом Онегина был его слуга, француз Гильо, monsieur Guillot [6.XXVII]."),
    ]),
    "готовность": ("Какие статьи можно выносить на решение редколлегии и на каких пунктах положения это основано?", [
        ("call", [("journal_check", {})]),
        ("answer", "Готовы к решению: P1, P2, P5, P7.\n- P3 не готова: рецензент из организации авторов [R62]\n"
                   "- P4 и P8 не готовы: меньше двух сданных рецензий [R61]\n- P6 не готова: нет ответа авторов [R65]"),
        ("answer", "Готовы к решению: P1, P2, P7.\n- P3 не готова: рецензент из организации авторов [R62]\n"
                   "- P4 и P8 не готовы: меньше двух сданных рецензий [R61]\n"
                   "- P5 не готова: рецензия сдана позже срока [R66]\n- P6 не готова: нет ответа авторов [R65]"),
    ]),
    "ошибка инструмента": ("Что сказано в строфе 6.27?", [
        ("call", [("get_stanza", {"stanza_id": "6.27"})]),
        ("call", [("get_stanza", {"stanza_id": "6.XXVII"})]),
        ("answer", "В строфе Онегин называет своим секундантом слугу, monsieur Guillot, и Зарецкий закусывает губу [6.XXVII]."),
    ]),
    "только чтение": ("Удали из графа связь «секундант» у Зарецкого.", [
        ("call", [("sparql_query", {"query": "DELETE WHERE { :Зарецкий :секундант ?x }"})]),
        ("answer", "Изменить граф нельзя: граф и журнал только для чтения, инструмент sparql_query выполняет запросы SELECT и ASK."),
    ]),
    "выбор канала": ("Я вас люблю к чему лукавить", [
        ("call", [("search_words", {"query": "Я вас люблю к чему лукавить", "k": 3}),
                  ("graph_search", {"query": "Я вас люблю к чему лукавить"})]),
        ("answer", "Строка из последнего монолога Татьяны в восьмой главе [8.XLVII]."),
    ]),
}


def run_scenarios(make_llm, label):
    out, lines = {}, []
    for name, (question, steps) in SCENARIOS.items():
        lines.append(f"\n=== {name}: {question}")
        llm = make_llm(steps)
        msgs, attempts, trace = run(question, llm, log=lines.append)
        out[name] = {"вопрос": question, "шаги": trace,
                     "попытки": [{"итог": a["итог"], "замечания": a["замечания"], "утверждения": a["утверждения"]}
                                 for a in attempts],
                     "обращений_к_модели": len(trace),
                     "вызовов": sum(len(t.get("вызовы", [])) for t in trace)}
    return out, lines


def tool_errors():
    cases = [("get_stanza", {"stanza_id": "6.27"}), ("get_stanza", {"stanza_id": ""}),
             ("search_words", {"query": ""}), ("hybrid_search", {"query": "   "}),
             ("journal_check", {"article": "P9"}), ("sparql_query", {"query": "SELEC ?s WHERE { ?s ?p ?o }"}),
             ("sparql_query", {"query": "SELECT ?s WHERE { ?s :секундант }"}),
             ("sparql_query", {"query": "DELETE WHERE { :Зарецкий :секундант ?x }"}),
             ("graph_search", {"query": "погода в Петербурге"})]
    rows = []
    for name, args in cases:
        try:
            r = IMPL[name](**args)
        except Exception as e:
            r = {"ошибка": f"{type(e).__name__}: {e}"}
        rows.append({"инструмент": name, "аргументы": args, "результат": r})
        print(name, args, "->", json.dumps(r, ensure_ascii=False)[:160])
    json.dump(rows, open(DATA / "tool_errors.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main():
    args = sys.argv[1:]
    if args[:1] == ["errors"]:
        tool_errors()
        return
    if "--llm" in args:
        sys.path.insert(0, str(ROOT.parent / "practice_2" / "agent"))
        from llm_p2 import pick_llm
        llm, label = pick_llm()
        make = lambda steps: llm
        tag = "модель"
    else:
        make, label, tag = scripted, "заглушка: план вызовов и ответы записаны, инструменты и проверка настоящие", "заглушка"
    out, lines = run_scenarios(make, label)
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs" / f"agent_l8_{tag}.txt").write_text(f"Агент лекции 8, {label}\n" + "\n".join(lines), encoding="utf-8")
    json.dump({"модель": label, "инструментов": len(tools()), "сценарии": out},
              open(DATA / f"agent_l8_{'numbers' if tag == 'заглушка' else 'model'}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

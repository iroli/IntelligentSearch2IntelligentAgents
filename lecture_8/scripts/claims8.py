#!/usr/bin/env python3
"""Опыты лекции 8: проверка утверждений ответа запросами SPARQL к графу знаний.

Утверждение ответа записывается тройкой (субъект, связь, объект) в словаре графа, проверка даёт один из исходов:
  подтверждено   в графе есть факт, запрос ASK возвращает true;
  опровергнуто   факта нет, и в графе есть другой объект той же связи, у которой объект один (функциональная связь),
                 или нарушено правило реестра;
  нет в графе    факта нет и противоречия нет: в открытом мире отсутствие факта его не опровергает;
  не проверено   в ответе нет значения (местоимение, пустой ответ) или вопрос вне словаря графа.

Часть «Онегин». Вопрос задаёт связь и один её конец, ответ модели даёт другой конец. Шаблоны вопросов:
  «Кто был секундантом X?»        (A, секундант, X), у дуэлянта один секундант;
  «Как звали няню X?»             (X, няня, A), няня одна;
  «Кто убил X на дуэли?»          A участвовал в событии, которое привело к гибели X, A не X и не секундант (правило);
  «Куда Ларины повезли X?»        место события, где участвуют X и Ларина, место у события одно;
  «Как давно князь женат на X?»   брак записан связью «муж», длительности в графе нет.
Конец A находится связыванием слов ответа с подписями узлов (класс Onegin лекции 7). Если ответ называет что-то,
чего в графе нет («Елизавета»), исход зависит от допущения уникальных имён: с ним разные имена обозначают разные
объекты, и функциональная связь опровергает ответ; без него (так в OWL) новое имя может обозначать известный объект,
и исход «нет в графе».
Проверяются все ответы модели лекции 7 (8 постановок) и лекции 8 (7 вариантов контекста) на 16 вопросов.

Часть «Положение». Реестр рецензий закрыт: в журнале записаны все рецензии, поэтому отсутствие записи значимо.
Утверждения «статья готова» и «статья не готова по пункту N» берутся из ответов двух моделей практикума 2
(data/answers_p2.json, копия записанных прогонов) и проверяются запросами SPARQL к журналу по пунктам 6.1, 6.2, 6.5 и 6.6 положения.

Запуск: python3 scripts/claims8.py   → data/claims_numbers.json
"""
import csv, datetime, json, pathlib, re, sys

import rdflib
from rdflib import Literal, Namespace
from rdflib.namespace import XSD

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
sys.path.insert(0, str(HERE))
from onegin_graph import Onegin, stems  # noqa: E402

ON = "http://example.org/onegin#"
PRE_ON = f"PREFIX : <{ON}>\nPREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
RV = Namespace("http://example.org/review.owl#")
PRE_RV = "PREFIX rv: <http://example.org/review.owl#>\n"
DEADLINE_DAYS = 21
QA = list(csv.DictReader(open(DATA / "qa_onegin.csv", encoding="utf-8")))
STOP = stems("он она оно они его её их был была были было звали зовут ответ вопрос это этот эта тот та "
             "в во на по у к с из за о об от до для при не нет да и а но или же ли бы то как так кто что где куда "
             "который которая которые сколько лет год года между вопрос ответ встреча встречаются")

# ---------------------------------------------------------------- «Онегин»
OG = Onegin()
G = OG.g
PERSONS = sorted(e for e, k in OG.kind.items() if k & {"ГлавныйГерой", "Второстепенный"})
PLACES = sorted(e for e, k in OG.kind.items() if "Место" in k)


def ask(q):
    return bool(G.query(PRE_ON + q).askAnswer)


def select(q):
    return [tuple(str(x).split("#")[-1] for x in row) for row in G.query(PRE_ON + q)]


TEMPLATES = [
    # (имя, образец вопроса, пул ответа, функция: (X, A) -> (запрос ASK, запрос SELECT единственного объекта))
    ("секундант", re.compile(r"секундант\w*\s+(\w+)", re.I), PERSONS,
     lambda X, A: (f"ASK {{ :{A} :секундант :{X} }}", f"SELECT ?s WHERE {{ ?s :секундант :{X} }}")),
    ("няня", re.compile(r"няню\s+(\w+)", re.I), PERSONS,
     lambda X, A: (f"ASK {{ :{X} :няня :{A} }}", f"SELECT ?n WHERE {{ :{X} :няня ?n }}")),
    ("убил", re.compile(r"убил\w*\s+(\w+)", re.I), PERSONS,
     lambda X, A: (f"ASK {{ ?g :участник :{X} ; rdfs:label ?l . FILTER(STRSTARTS(STR(?l), \"гибель\")) "
                   f"?e :привелоК ?g ; :участник :{A} . FILTER(:{A} != :{X}) "
                   f"FILTER NOT EXISTS {{ :{A} :секундант ?d }} }}",
                   f"SELECT ?k WHERE {{ ?g :участник :{X} ; rdfs:label ?l . FILTER(STRSTARTS(STR(?l), \"гибель\")) "
                   f"?e :привелоК ?g ; :участник ?k . FILTER(?k != :{X}) "
                   f"FILTER NOT EXISTS {{ ?k :секундант ?d }} }}")),
    ("повезли", re.compile(r"повезли\s+(\w+)", re.I), PLACES,
     lambda X, A: (f"ASK {{ ?e :участник :{X}, :Ларина ; :место :{A} }}",
                   f"SELECT ?m WHERE {{ ?e :участник :{X}, :Ларина ; :место ?m }}")),
    ("женат", re.compile(r"женат\w*\s+на\s+(\w+)", re.I), None, None),
]


TWORDS = {"секундант": "секундантом секундант секунданты", "няня": "няня няню звали звать", "убил": "убил убит убивает дуэли дуэль",
          "повезли": "повезли везли", "женат": "женат"}
ACTIVE_KILL = re.compile(r"(\w+)\s+(?:убил|убивает|убьёт|застрелил)\s+(\w+)", re.I)
PRONOUN = re.compile(r"^\s*(?:он|она|они)\b", re.I)


def fz(a, b):
    """Основы совпадают, если одна продолжает другую: Snowball режет «Татьяна» до «татья», «Татьяну» до «татьян»."""
    return a == b or (min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)))


def fminus(A, B):
    return {a for a in A if not any(fz(a, b) for b in B)}


def link_residue(residue, pool, exclude=()):
    """Узел пула, подпись которого состоит из слов остатка ответа хотя бы наполовину."""
    best = None
    for e in pool:
        if e in exclude:
            continue
        for lab in OG.labels.get(e, []):
            ls = stems(lab)
            hit = sum(1 for l in ls if any(fz(l, r) for r in residue))
            if hit and hit / len(ls) >= 0.5:
                key = (hit / len(ls), hit)
                if best is None or key > best[0]:
                    best = (key, e)
    return best[1] if best else None


def onegin_claim(question, answer):
    """Утверждение ответа на вопрос и исход проверки с допущением уникальных имён (УИ) и без него."""
    if re.search(r"ответа\s+нет|не\s+имеет\s+ответа|не\s+назван", answer, re.I):
        return {"шаблон": None, "исход": "отказ", "исход_без_УИ": "отказ"}
    for name, pat, pool, make in TEMPLATES:
        m = pat.search(question)
        if not m:
            continue
        X = link_residue(stems(m.group(1)), PERSONS)
        body = re.sub(r"^\s*Вопрос:.*?Ответ:\s*", "", answer, flags=re.S).strip()
        base = {"шаблон": name, "X": X}
        if PRONOUN.search(body):
            return {**base, "A": None, "исход": "не проверено", "исход_без_УИ": "не проверено",
                    "пояснение": "подлежащее выражено местоимением"}
        a_st = stems(body) - STOP
        residue = fminus(a_st, stems(question) | stems(TWORDS[name]))
        if make is None:              # брак записан, длительности нет
            out = "нет в графе" if residue else "не проверено"
            return {**base, "A": None, "запрос": "ASK { :Татьяна :муж :Князь }", "исход": out, "исход_без_УИ": out,
                    "пояснение": "связь «муж» есть, длительности брака в графе нет"}
        A = None
        if name == "убил":            # «Ленский убивает Евгения»: подлежащее и дополнение по порядку слов
            mk = ACTIVE_KILL.search(body)
            if mk:
                subj = link_residue(stems(mk.group(1)), PERSONS)
                obj = link_residue(stems(mk.group(2)), PERSONS)
                if subj and obj:
                    A, X = subj, obj
                    base["X"] = X
        if A is None and residue:
            A = link_residue(residue, pool, exclude={X})
        if A is None and not residue:
            rest = fminus(a_st, stems(TWORDS[name]))
            labels_x = set().union(*[stems(l) for l in OG.labels.get(X, [])]) if X else set()
            if rest and not fminus(rest, labels_x):
                A = X                 # «Ленский убил Ленского», «Татьяна.»
            else:
                return {**base, "A": None, "исход": "не проверено", "исход_без_УИ": "не проверено",
                        "пояснение": "ответ не называет значения"}
        if A is None:
            q_ask, q_sel = make(X, "НЕИЗВЕСТНО")
            known = [r[0] for r in select(q_sel)]
            return {**base, "A": " ".join(sorted(residue)), "запрос": q_sel, "в_графе": known,
                    "исход": "опровергнуто" if known else "нет в графе", "исход_без_УИ": "нет в графе",
                    "пояснение": "ответ называет то, чего нет в графе"}
        q_ask, q_sel = make(X, A)
        if ask(q_ask):
            return {**base, "A": A, "запрос": q_ask, "исход": "подтверждено", "исход_без_УИ": "подтверждено"}
        known = [r[0] for r in select(q_sel)]
        out = "опровергнуто" if known else "нет в графе"
        return {**base, "A": A, "запрос": q_ask, "в_графе": known, "исход": out, "исход_без_УИ": out}
    return {"шаблон": None, "исход": "вне словаря графа", "исход_без_УИ": "вне словаря графа"}


def onegin_part():
    l7 = json.load(open(DATA / "onegin_rag_answers.json", encoding="utf-8"))["answers"]
    p8 = DATA / "rag8_answers.json"
    l8 = json.load(open(p8, encoding="utf-8"))["answers"] if p8.exists() else {}
    key = {q["id"]: q for q in QA}
    rows = []
    for src, data in (("лекция 7", l7), ("лекция 8", l8)):
        for qid, setups in data.items():
            for setup, a in setups.items():
                if src == "лекция 8" and a.get("источник") == "лекция 7":
                    continue                     # тот же ответ уже взят из лекции 7
                ans = a["ответ"]
                qa = key[qid]
                body = re.sub(r"\[\d\.[^\]]+\]", " ", ans).strip()
                k = qa["ключ"].strip()
                refusal = bool(re.search(r"ответа\s+нет|не\s+имеет\s+ответа|не\s+назван|не\s+указ|не\s+упомина", body, re.I))
                correct = refusal if not k else (not refusal and bool(re.search(k, body.lower())))
                c = onegin_claim(qa["вопрос"], body)
                rows.append({"источник": src, "вопрос": qid, "постановка": setup, "ответ": ans, "верно_по_ключу": correct, **c})
    covered = [r for r in rows if r["шаблон"]]
    def table(field):
        t = {}
        for r in covered:
            t.setdefault(r[field], {"верно": 0, "неверно": 0})
            t[r[field]]["верно" if r["верно_по_ключу"] else "неверно"] += 1
        return t
    qs = sorted({r["вопрос"] for r in covered})
    summary = {"ответов": len(rows), "вопросов_в_словаре_графа": qs, "ответов_в_словаре_графа": len(covered),
               "исходы_с_УИ": table("исход"), "исходы_без_УИ": table("исход_без_УИ")}
    examples = {}
    for r in covered:
        tag = (r["шаблон"], r["исход"], r.get("A"))
        if tag not in examples:
            examples[tag] = {k: r[k] for k in ("вопрос", "постановка", "источник", "ответ", "шаблон", "X", "A", "запрос",
                                               "исход", "исход_без_УИ", "верно_по_ключу") if k in r}
            if "в_графе" in r:
                examples[tag]["в_графе"] = r["в_графе"]
    return {"сводка": summary, "примеры": list(examples.values()), "все": rows}


# ---------------------------------------------------------------- положение: журнал рецензий
RULES = {
    "R61": ("6.1", "сданных рецензий меньше двух",
            "SELECT ?a (COUNT(?r) AS ?n) WHERE { ?a a rv:Статья . OPTIONAL { ?r rv:на_статью ?a ; rv:сдано ?s } } "
            "GROUP BY ?a HAVING (COUNT(?r) < 2)"),
    "R62": ("6.2", "рецензент из организации авторов",
            "SELECT ?a ?r ?o WHERE { ?r rv:на_статью ?a ; rv:рецензент ?p . ?p rv:из_организации ?o . "
            "?a rv:организация_авторов ?o }"),
    "R65": ("6.5", "у рецензии нет ответа авторов",
            "SELECT ?a ?r WHERE { ?r rv:на_статью ?a ; rv:сдано ?s . FILTER NOT EXISTS { ?r rv:ответ_авторов true } }"),
    "R66": ("6.6", "рецензия сдана позже срока",
            "SELECT ?a ?r ?s ?d WHERE { ?r rv:на_статью ?a ; rv:сдано ?s ; rv:срок ?d . FILTER(?s > ?d) }"),
}


def journal():
    g = rdflib.Graph()
    g.parse(str(DATA / "review.owl"), format="xml")
    for s, o in list(g.subject_objects(RV["назначено"])):
        g.add((s, RV["срок"], Literal(datetime.date.fromisoformat(str(o)) + datetime.timedelta(days=DEADLINE_DAYS),
                                      datatype=XSD.date)))
    return g


def violations(g):
    sh = lambda x: str(x).split("#")[-1]
    out = {}
    for code, (num, text, q) in RULES.items():
        for row in g.query(PRE_RV + q):
            art = sh(row[0])
            out.setdefault(art, {}).setdefault(code, []).append([sh(x) if isinstance(x, rdflib.URIRef) else str(x)
                                                                 for x in row])
    return out


def parse_answer(text):
    """Утверждения ответа: «готова» из строки «Готовы к решению», «не готова по пункту» из строк со ссылкой на R6x."""
    claims = []
    for line in text.splitlines():
        if re.match(r"\s*Готовы к решению", line):
            for p in re.findall(r"P\d", line.split("[")[0]):
                claims.append({"статья": p, "утверждение": "готова", "строка": line.strip()})
            continue
        codes = re.findall(r"R6[1256]", line)
        arts = re.findall(r"\bP\d\b", line)
        if codes and arts and not re.match(r"\s*\*\*P\d и P\d:\*\*", line):
            for p in arts:
                claims.append({"статья": p, "утверждение": "не готова", "пункт": codes[-1], "строка": line.strip()})
    return claims


def check_reg_claim(c, viol, articles):
    v = viol.get(c["статья"], {})
    if c["статья"] not in articles:
        return "нет в графе", []
    if c["утверждение"] == "готова":
        return ("опровергнуто", v) if v else ("подтверждено", {})
    if c["пункт"] in v:
        return "подтверждено", {c["пункт"]: v[c["пункт"]]}
    return ("опровергнуто основание", v) if v else ("опровергнуто", {})


def reg_part():
    g = journal()
    sh = lambda x: str(x).split("#")[-1]
    articles = sorted({sh(a) for a in g.subjects(rdflib.RDF.type, RV["Статья"])})
    viol = violations(g)
    ready = [a for a in articles if a not in viol]
    out = {"статьи": articles, "готовы_по_запросам": ready,
           "нарушения": {a: {c: rows for c, rows in v.items()} for a, v in sorted(viol.items())},
           "запросы": {c: {"пункт": n, "нарушение": t, "SPARQL": q} for c, (n, t, q) in RULES.items()}, "ответы": {}}
    answers = json.load(open(DATA / "answers_p2.json", encoding="utf-8"))   # ответы двух моделей практикума 2
    for name, d in answers.items():
        text = d["ответ"]
        claims = parse_answer(text)
        for c in claims:
            c["исход"], c["свидетели"] = check_reg_claim(c, viol, articles)
        out["ответы"][name] = {"модель": d.get("модель"), "ответ": text, "утверждения": claims,
                               "исходы": {s: sum(1 for c in claims if c["исход"] == s) for s in
                                          ("подтверждено", "опровергнуто", "опровергнуто основание", "нет в графе")}}
    return out


def main():
    res = {"онегин": onegin_part(), "положение": reg_part()}
    s = res["онегин"]["сводка"]
    print("Онегин: ответов", s["ответов"], "в словаре графа", s["ответов_в_словаре_графа"], "вопросы", s["вопросов_в_словаре_графа"])
    print("  с допущением уникальных имён:", s["исходы_с_УИ"])
    print("  без него:", s["исходы_без_УИ"])
    for e in res["онегин"]["примеры"]:
        print("   ", e["вопрос"], e["постановка"], "|", e["ответ"][:60].replace("\n", " "), "|", e["шаблон"], e.get("A"),
              "→", e["исход"], "/", e["исход_без_УИ"], "| ключ:", e["верно_по_ключу"])
    r = res["положение"]
    print("Положение: готовы по запросам", r["готовы_по_запросам"])
    print("  нарушения:", json.dumps(r["нарушения"], ensure_ascii=False))
    for name, a in r["ответы"].items():
        print(" ", name, a["исходы"])
        for c in a["утверждения"]:
            print("     ", c["статья"], c["утверждение"], c.get("пункт", ""), "→", c["исход"])
    json.dump(res, open(DATA / "claims_numbers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

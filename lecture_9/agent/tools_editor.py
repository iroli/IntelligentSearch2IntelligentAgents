#!/usr/bin/env python3
"""Агент редактора сборника: инструменты лекций 1–7 над положением о рецензировании и журналом рецензий.

Данные лежат в data/ (копии из lecture3 и lecture7):
  corpus_Aprime_standards.csv  положение: 31 запись, 6 разделов (S), 11 терминов (T), 14 требований (R), связи «зависит от»
  review.owl                   онтология лекций 2 и 3: те же записи, статьи P1–P8, 14 рецензий, рецензенты, организации
  reviews.csv                  журнал рецензий, 14 строк
  shapes.ttl                   формы SHACL лекции 3: пять требований положения и две проверки записи
  emb_reg_bgem3.npy            векторы BGE-M3 записей положения, emb_reg_q_bgem3.npy векторы 16 запросов выборки
  queries_Aprime.csv           16 запросов к положению с разметкой нужных записей

Инструмент          лекция  что делает
search_words        5       поиск по словам BM25F, поле «название» с весом 2
search_vectors      6       поиск по смыслу: косинус векторов BGE-M3
get_record          7       полный текст записи по номеру: искать по малому, читать запись целиком
graph_deps          1, 4    записи, от которых зависит запись: запрос SPARQL с путём зависит_от или зависит_от+
sparql_query        4       любой запрос SELECT или ASK к графу онтологии
check_consistency   2       непротиворечивость записи: машина вывода Pellet
ready_articles      2, 3    статьи класса ГотоваяКРешениюСтатья после замыкания мира и причины для остальных
validate_data       3       отчёт форм SHACL с номерами требований
article_reviews     1       строки журнала по статье и дни до сдачи рецензии
verify_answer       7       сверка ссылок ответа с результатами инструментов (добавляет ask.py и mcp_server.py)

Числа в описаниях инструментов измерены на 16 запросах к положению в лекциях 5 и 6 (lecture6/data/extra_numbers.json).
"""
import contextlib, csv, datetime, io, json, os, pathlib, re, shutil, sys, warnings

import numpy as np
import rdflib
from rdflib import Literal, XSD

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))
from search_bm25 import Pipeline, Index  # noqa: E402

warnings.filterwarnings("ignore")
for _k, _v in (("USE_TF", "0"), ("TRANSFORMERS_NO_TF", "1"), ("TOKENIZERS_PARALLELISM", "false")):
    os.environ.setdefault(_k, _v)                    # без TensorFlow и без предупреждений токенизатора
DOMAIN = "editor"
AGENTS_MD = HERE / "AGENTS.md"
RV = rdflib.Namespace("http://example.org/review.owl#")
SH = rdflib.Namespace("http://www.w3.org/ns/shacl#")
PREFIXES = "PREFIX rv: <http://example.org/review.owl#>\nPREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
DEADLINE_DAYS = 21                                   # требование 6.6: рецензия сдаётся за 21 день

# ---------------------------------------------------------------- данные
ROWS = list(csv.DictReader(open(DATA / "corpus_Aprime_standards.csv", encoding="utf-8")))
REC = {r["id"]: r for r in ROWS}
IDS = [r["id"] for r in ROWS]
IDX = Index([{"название": r["название"], "формулировка": r["формулировка"]} for r in ROWS],
            Pipeline(), {"название": 2.0, "формулировка": 1.0}, IDS)
REVIEWS = list(csv.DictReader(open(DATA / "reviews.csv", encoding="utf-8")))
ARTICLES = sorted({r["статья"] for r in REVIEWS})
E = np.load(DATA / "emb_reg_bgem3.npy")
QV = np.load(DATA / "emb_reg_q_bgem3.npy")
QUERIES = {q["запрос"]: i for i, q in enumerate(csv.DictReader(open(DATA / "queries_Aprime.csv", encoding="utf-8")))}

G = rdflib.Graph()                                   # один граф для SPARQL и SHACL: онтология и срок по 6.6
G.parse(str(DATA / "review.owl"), format="xml")
for _s, _o in list(G.subject_objects(RV["назначено"])):
    G.add((_s, RV["срок"], Literal(datetime.date.fromisoformat(str(_o)) + datetime.timedelta(days=DEADLINE_DAYS),
                                   datatype=XSD.date)))
SHAPES = rdflib.Graph()
SHAPES.parse(str(DATA / "shapes.ttl"), format="turtle")

_ID = re.compile(r"(?<![\w])(?:[RST]\d{2}|P\d)(?!\d)")
_LATIN = [(re.compile(r"[Рр](?=\d(?!\d))"), "P"),       # «Р5» кириллицей: статья P5
          (re.compile(r"[Рр](?=\d\d)"), "R"),          # «Р66»: требование R66
          (re.compile(r"[Сс](?=\d\d)"), "S"),
          (re.compile(r"[Тт](?=\d\d)"), "T")]


def latin(text):
    """Кириллические буквы в номерах записей и статей заменяются латинскими по числу цифр за буквой."""
    text = str(text)
    for pat, rep in _LATIN:
        text = pat.sub(rep, text)
    return text


def norm_id(x):
    """Номер записи или статьи: латиница, верхний регистр, без пробелов."""
    return latin(str(x).strip().replace(" ", "")).upper()


def ids_in(text):
    """Номера записей и статей в тексте, кириллические буквы приводятся к латинице."""
    return _ID.findall(latin(text))


def order(i):
    """Порядок записей: разделы, требования, термины, внутри по номеру."""
    return ({"S": 0, "R": 1, "T": 2}.get(i[:1], 3), i)


def short(x):
    s = str(x)
    return s.split("#")[-1] if s.startswith("http") else s


# ---------------------------------------------------------------- поиск: лекции 5 и 6
def search_words(query: str, k: int = 5):
    return [{"запись": d, "название": REC[d]["название"], "оценка": round(s, 2)} for d, s in IDX.bm25f(query, k=int(k))]


_bge = []


def _vector(query):
    """Вектор запроса: готовый для 16 запросов выборки, иначе модель BGE-M3 из локального кэша."""
    if query in QUERIES:
        return QV[QUERIES[query]]
    if not _bge:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        with contextlib.redirect_stdout(sys.stderr):
            from sentence_transformers import SentenceTransformer
            _bge.append(SentenceTransformer("BAAI/bge-m3", device="cpu"))
    with contextlib.redirect_stdout(sys.stderr):
        return _bge[0].encode([query], normalize_embeddings=True)[0]


def search_vectors(query: str, k: int = 5):
    s = E @ _vector(query)
    return [{"запись": IDS[i], "название": REC[IDS[i]]["название"], "косинус": round(float(s[i]), 3)}
            for i in np.argsort(-s)[:int(k)]]


def get_record(record_id: str):
    rid = norm_id(record_id)
    r = REC.get(rid)
    if r is None:
        return {"ошибка": f"записи {record_id} нет в положении: номера вида R66, S06, T10"}
    return {"запись": rid, "тип": r["тип"], "название": r["название"], "формулировка": r["формулировка"],
            "зависит_от": [x for x in r["зависит_от"].split(";") if x], "источник": r["источник"]}


# ---------------------------------------------------------------- граф и SPARQL: лекции 1 и 4
DEPS = "SELECT DISTINCT ?d WHERE { rv:%s rv:зависит_от%s ?d }"


def graph_deps(record_id: str, all_levels: bool = False):
    rid = norm_id(record_id)
    if rid not in REC:
        return {"ошибка": f"записи {record_id} нет в положении: номера вида R65, S06, T10"}
    q = DEPS % (rid, "+" if all_levels else "")
    found = sorted({short(row[0]) for row in G.query(PREFIXES + q)}, key=order)
    return {"запись": rid, "запрос SPARQL": q, "уровни": "все, путь зависит_от+" if all_levels else "один шаг",
            "зависит_от": [{"запись": d, "название": REC[d]["название"]} for d in found if d in REC]}


def sparql_query(query: str, limit: int = 20):
    text = query.strip()
    if not re.match(r"(?is)^\s*(PREFIX\s+\S+\s*<[^>]*>\s*)*(SELECT|ASK)\b", text):
        return {"ошибка": "разрешены только запросы SELECT и ASK"}
    if "PREFIX rv:" not in text:
        text = PREFIXES + text
    try:
        res = G.query(text)
    except Exception as e:                            # синтаксическая ошибка идёт модели текстом
        return {"ошибка": f"{type(e).__name__}: {str(e)[:200]}"}
    if res.type == "ASK":
        return {"ответ": bool(res.askAnswer)}
    rows = [{str(v): short(row[v]) for v in res.vars if row[v] is not None} for row in res]
    return {"строк": len(rows), "строки": rows[:int(limit)]}


# ---------------------------------------------------------------- онтология и машина вывода: лекции 2 и 3
_onto = {}


def _pellet(world, onto):
    from owlready2 import sync_reasoner_pellet, OwlReadyInconsistentOntologyError
    buf = io.StringIO()
    try:
        with contextlib.redirect_stderr(buf), contextlib.redirect_stdout(buf):
            with onto:
                sync_reasoner_pellet(world, infer_property_values=True, debug=0)
        return True, ""
    except OwlReadyInconsistentOntologyError as e:
        return False, str(e)[:300]


def _reasons(onto, a):
    """Почему статья не в классе ГотоваяКРешениюСтатья: факты журнала и аксиомы определения (лекция 3)."""
    reviews = [r for r in onto.Рецензия.instances() if r.на_статью == a]
    out = []
    for t in a.нарушает:
        out.append(f"нарушает {t.name} ({t.label[0] if t.label else t.name}): выведено правилом 6.2")
    no_answer = [r.name for r in reviews if r.сдано and not r.ответ_авторов]
    if no_answer:
        out.append("ответ авторов не записан (6.5): " + ", ".join(no_answer))
    done = sum(1 for r in reviews if r.сдано)
    if done < 2:
        out.append(f"сданных рецензий {done}, требуется не меньше двух (6.1)")
    return out


def _ontology():
    """Онтология лекции 2 с классами лекции 3, два прогона Pellet: в открытом мире и после замыкания."""
    if _onto:
        return _onto
    from owlready2 import World, DataProperty, FunctionalProperty, Not, close_world
    if shutil.which("java") is None:
        _onto.update(java=False)
        return _onto
    world = World()
    onto = world.get_ontology((DATA / "review.owl").resolve().as_uri()).load()
    with onto:
        class срок(DataProperty, FunctionalProperty):
            domain = [onto.Рецензия]
            range = [datetime.date]
        for r in onto.Рецензия.instances():
            if r.назначено:
                r.срок = r.назначено + datetime.timedelta(days=DEADLINE_DAYS)

        class СданнаяРецензия(onto.Рецензия):
            equivalent_to = [onto.Рецензия & onto.сдано.min(1, datetime.date)]

        class ГотоваяКРешениюСтатья(onto.Статья):
            equivalent_to = [onto.Статья
                             & onto.имеет_рецензию.min(2, СданнаяРецензия)
                             & onto.имеет_рецензию.only(onto.Рецензия & onto.ответ_авторов.value(True))
                             & Not(onto.нарушает.some(onto.Требование))]
    ok, msg = _pellet(world, onto)
    if ok:
        with onto:
            for a in onto.Статья.instances():
                close_world(a, Properties=[onto.имеет_рецензию, onto.нарушает])
        ok, msg = _pellet(world, onto)
    ready = sorted(x.name for x in ГотоваяКРешениюСтатья.instances()) if ok else []
    why = {a.name: _reasons(onto, a) for a in sorted(onto.Статья.instances(), key=lambda x: x.name)
           if ok and a.name not in ready}
    _onto.update(java=True, consistent=ok, message=msg, ready=ready, why=why)
    return _onto


def check_consistency():
    o = _ontology()
    if not o["java"]:
        return {"ошибка": "Java не найдена: машина вывода Pellet недоступна"}
    return {"непротиворечива": o["consistent"], **({"объяснение": o["message"]} if not o["consistent"] else {})}


def ready_articles():
    o = _ontology()
    if not o["java"]:
        return {"ошибка": "Java не найдена: машина вывода Pellet недоступна"}
    if not o["consistent"]:
        return {"ошибка": "запись противоречива, выводы недоступны"}
    return {"готовы": o["ready"],
            "основание": ("класс ГотоваяКРешениюСтатья после замыкания мира: не меньше двух сданных рецензий (6.1), "
                          "у всех рецензий ответ авторов (6.5), нет нарушений (6.2). Срок 6.6 в выражение класса не входит"),
            "почему_не_готовы": o["why"]}


# ---------------------------------------------------------------- формы SHACL: лекция 3
def validate_data():
    from pyshacl import validate
    ok, report, _ = validate(G, shacl_graph=SHAPES, inference="none")
    rows = []
    for r in report.subjects(rdflib.RDF.type, SH.ValidationResult):
        node = short(report.value(r, SH.focusNode))
        msg = str(report.value(r, SH.resultMessage))
        num = msg.split(":")[0] if re.match(r"\d\.\d:", msg) else ""
        art = re.search(r"P\d", node)
        rows.append({"узел": node, "статья": art.group(0) if art else "",
                     "запись": ("R" + num.replace(".", "")) if num else "",
                     "сообщение": msg, "строгость": short(report.value(r, SH.resultSeverity))})
    rows.sort(key=lambda x: (x["строгость"] != "Violation", x["статья"], x["узел"]))
    bad = sorted({x["статья"] for x in rows if x["статья"] and x["строгость"] == "Violation"})
    return {"прошло": bool(ok), "статьи_с_нарушениями": bad, "нарушения": rows}


# ---------------------------------------------------------------- журнал: лекция 1
def article_reviews(article: str):
    art = norm_id(article)
    rows = [r for r in REVIEWS if r["статья"] == art]
    if not rows:
        return {"ошибка": f"статьи {article} нет в журнале: статьи {', '.join(ARTICLES)}"}
    out = []
    for r in rows:
        d0 = datetime.date.fromisoformat(r["назначено"])
        d1 = datetime.date.fromisoformat(r["сдано"]) if r["сдано"] else None
        out.append({"рецензент": r["рецензент"], "организация рецензента": r["рецензент_организация"],
                    "назначено": r["назначено"], "сдано": r["сдано"] or "не сдана",
                    "дней до сдачи": (d1 - d0).days if d1 else None,
                    "срок по 6.6": str(d0 + datetime.timedelta(days=DEADLINE_DAYS)),
                    "оценка": r["оценка"], "шкала": r["шкала"], "ответ авторов": r["ответ_авторов"]})
    return {"статья": art, "организация авторов": rows[0]["авторы_организация"], "рецензий": len(out), "строки": out}


# ---------------------------------------------------------------- описания для модели
def _fn(name, description, props=None, required=()):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props or {}, "required": list(required)}}}


Q = {"query": {"type": "string", "description": "запрос словами"},
     "k": {"type": "integer", "description": "сколько записей вернуть, по умолчанию 5"}}
TOOLS = [
    _fn("search_vectors",
        "Поиск по смыслу (BGE-M3) по 31 записи положения о статьях. На 16 запросах к положению NDCG@10 = 0,92, "
        "средний обратный ранг 1,0. Находит запись и тогда, когда у вопроса и записи нет общих слов. "
        "Выдача не бывает пустой: последние места часто чужие.", Q, ["query"]),
    _fn("search_words",
        "Поиск по словам (BM25F, название с весом 2) по 31 записи положения. На тех же 16 запросах NDCG@10 = 0,75. "
        "Находит номера пунктов, термины и редкие слова. На вопросе своими словами может не найти ничего нужного: "
        "на запросе о сроке подготовки отзыва NDCG@10 = 0.", Q, ["query"]),
    _fn("get_record",
        "Полный текст записи положения по номеру: R66 (требование 6.6), S06 (раздел 6), T10 (термин). "
        "Поиск возвращает только названия, формулировку даёт этот инструмент.",
        {"record_id": {"type": "string", "description": "номер записи, например R66"}}, ["record_id"]),
    _fn("graph_deps",
        "Записи положения, от которых зависит запись: запрос SPARQL к графу связей «зависит от». "
        "all_levels=false даёт один шаг, true даёт всю цепочку (путь зависит_от+). Для R65 один шаг даёт 4 записи, "
        "цепочка 14.",
        {"record_id": {"type": "string", "description": "номер записи, например R65"},
         "all_levels": {"type": "boolean", "description": "true: вся цепочка зависимостей"}}, ["record_id"]),
    _fn("sparql_query",
        "Запрос SPARQL SELECT или ASK к графу онтологии, префикс rv: подставляется сам. Классы: rv:Статья, rv:Рецензия, "
        "rv:Рецензент, rv:Организация, rv:Раздел, rv:Термин, rv:Требование. Свойства: rv:на_статью, rv:рецензент, "
        "rv:из_организации, rv:организация_авторов, rv:зависит_от, rv:назначено, rv:сдано, rv:срок, rv:оценка, "
        "rv:шкала, rv:ответ_авторов. Индивиды: статьи P1–P8, рецензии рец_P5_Rv3, записи R66, S06, T10. "
        "Возвращает не больше 20 строк. Для зависимостей проще graph_deps.",
        {"query": {"type": "string", "description": "текст запроса SPARQL"}}, ["query"]),
    _fn("check_consistency",
        "Проверка непротиворечивости онтологии машиной вывода Pellet. Если запись противоречива, выводам о статьях "
        "верить нельзя."),
    _fn("ready_articles",
        "Статьи, которые машина вывода относит к классу «готовая к решению» после замыкания мира, и причины для остальных "
        "статей (6.1, 6.2, 6.5). Срок рецензирования 6.6 машина не проверяет: его проверяет validate_data."),
    _fn("validate_data",
        "Проверка журнала рецензий формами SHACL: отчёт с нарушениями, номером требования положения и строгостью. "
        "Violation означает, что статью нельзя выносить на решение, Warning только предупреждает."),
    _fn("article_reviews",
        "Строки журнала рецензий по статье: рецензент и его организация, даты назначения и сдачи, дни до сдачи, "
        "срок по 6.6, оценка, шкала, ответ авторов.",
        {"article": {"type": "string", "description": "статья P1–P8"}}, ["article"]),
]
IMPL = {"search_words": search_words, "search_vectors": search_vectors, "get_record": get_record,
        "graph_deps": graph_deps, "sparql_query": sparql_query, "check_consistency": check_consistency,
        "ready_articles": ready_articles, "validate_data": validate_data, "article_reviews": article_reviews}

ID_RE = _ID


def source_text(i):
    """Текст источника для атрибуции: формулировка записи положения."""
    r = REC.get(i)
    return (r["название"] + ". " + r["формулировка"]) if r else ""


READY_LINE = re.compile(r"готовы к решению\s*:\s*([^\n]*)", re.I)
NO_READY = re.compile(r"готовых к решению статей нет", re.I)


def check_domain(answer, results):
    """Решение о статьях: строка «Готовы к решению: …» против ready_articles за вычетом нарушений validate_data.
    Возвращает None, если в ответе такой строки нет."""
    m, none = READY_LINE.search(answer or ""), NO_READY.search(answer or "")
    if not m and not none:
        return None
    declared = sorted(set(re.findall(r"P\d", latin(m.group(1))))) if m else []
    ready = violated = None
    for name, _, text in results:
        try:
            data = json.loads(text)
        except ValueError:
            continue
        if name == "ready_articles" and "готовы" in data:
            ready = data["готовы"]
        if name == "validate_data" and "статьи_с_нарушениями" in data:
            violated = data["статьи_с_нарушениями"]
    if ready is None or violated is None:
        missing = [n for n, v in (("ready_articles", ready), ("validate_data", violated)) if v is None]
        return {"проверка": "решение о статьях", "заявлено": declared, "итог": "отклонён",
                "причина": "решение не подтверждено: в протоколе нет " + " и ".join(missing)}
    expected = sorted(set(ready) - set(violated))
    extra, lost = sorted(set(declared) - set(expected)), sorted(set(expected) - set(declared))
    return {"проверка": "решение о статьях", "заявлено": declared, "по инструментам": expected,
            "лишние": extra, "пропущены": lost, "итог": "принят" if not extra and not lost else "отклонён"}


# ---------------------------------------------------------------- вопросы и записанные планы для заглушки
SCENARIOS = {
    "готовность": (
        "Какие статьи можно выносить на решение редколлегии и на каких пунктах положения это основано?",
        [("check_consistency", {}), ("validate_data", {}), ("ready_articles", {}),
         ("graph_deps", {"record_id": "R65"})],
        "Готовы к решению: P1, P2, P7\n"
        "Онтология непротиворечива, машина вывода относит к готовым P1, P2, P5 и P7 [P1] [P2] [P5] [P7]. "
        "Решение принимается по требованию 6.5, которое зависит от раздела 6 и требований о числе рецензий "
        "и ответе на замечания [R65] [S06] [R61] [R64]. "
        "Статья P5 не готова: рецензия сдана позже срока по требованию 6.6 [P5] [R66]. "
        "P3 нарушает требование о независимости рецензента [P3] [R62], у P4 и P8 сданных рецензий меньше двух "
        "[P4] [P8] [R61], у P6 не записан ответ авторов [P6]."),
    "срок": (
        "Сколько недель даётся рецензенту на подготовку отзыва?",
        [("search_words", {"query": "недели подготовка отзыва"}), ("search_vectors", {"query": "срок подготовки отзыва"}),
         ("get_record", {"record_id": "R66"})],
        "Три недели: рецензия представляется в течение 21 дня с момента назначения рецензента [R66]."),
    "зависимости": (
        "На какие положения опирается требование 6.5 о принятии решения?",
        [("graph_deps", {"record_id": "R65"})],
        "Требование 6.5 зависит от раздела 6 о порядке рецензирования [S06], требований 6.1 о числе рецензий [R61] "
        "и 6.4 об ответе на замечания [R64] и термина «решение» [T10]."),
    "P5": (
        "Почему статью P5 нельзя выносить на решение, хотя машина вывода относит её к готовым?",
        [("ready_articles", {}), ("validate_data", {}), ("article_reviews", {"article": "P5"})],
        "Машина вывода проверяет число рецензий, ответ авторов и независимость рецензента, срока в выражении класса нет "
        "[P5]. Форма SHACL для требования 6.6 нашла нарушение: рецензия Rv3 сдана на 27-й день при сроке 21 день "
        "[P5] [R66]."),
    "нет ответа": (
        "Какой гонорар получает рецензент за отзыв?",
        [("search_vectors", {"query": "гонорар рецензента"}), ("search_words", {"query": "гонорар оплата рецензента"})],
        "В данных ответа нет: в положении нет записи об оплате рецензий."),
    "память": (
        "Сколько недель даётся рецензенту на подготовку отзыва?",
        [],
        "Три недели, 21 день с момента назначения рецензента [R66]."),
}

if __name__ == "__main__":
    for name in ("search_vectors", "search_words"):
        print(name, IMPL[name]("срок подготовки отзыва", 3))
    print(graph_deps("R65"))
    print(ready_articles())
    print(json.dumps(validate_data()["статьи_с_нарушениями"], ensure_ascii=False))

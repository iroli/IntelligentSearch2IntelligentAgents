#!/usr/bin/env python3
"""Агент лекции 7 над «Евгением Онегиным»: слова, векторы и связи графа, сверка ссылок ответа с протоколом.

Ядро agent_core.py то же, что во всех папках курса. Нового три вещи:
  graph_search   канал графа знаний: связывание запроса с узлами, обход связей «ответ на» и «привело к», строфы событий;
  контекст       каждый результат инструмента несёт номера строф, по ним ответ сверяется с источником;
  верификатор    check_citations: каждая строфа, на которую ссылается ответ, должна встретиться в результатах инструментов.
Модель здесь заглушка scripted_llm с записанным планом вызовов и записанным ответом. Инструменты работают по-настоящему.
Запуск: python3 scripts/agent_l7.py   (три сценария, протокол в runs/agent_l7_заглушка.txt)
"""
import sys, csv, json, re, io, pathlib, contextlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent; DATA = ROOT / "data"
sys.path.insert(0, str(HERE))
from agent_core import run_agent, scripted_llm
from search_bm25 import Pipeline, Index
import graph_experiments as gx

ROWS = list(csv.DictReader(open(DATA / "onegin_stanzas.csv", encoding="utf-8")))
IDS = [r["id"] for r in ROWS]
FIRST = {r["id"]: r["название"] for r in ROWS}
TEXT = {r["id"]: r["текст"] for r in ROWS}
IDX = Index([{"название": r["название"], "текст": r["текст"]} for r in ROWS], Pipeline(), {"название": 2.0, "текст": 1.0}, IDS)
OG = gx.Onegin()
E = np.load(DATA / "emb_bgem3.npy"); QV = np.load(DATA / "emb_onegin_q_bgem3.npy")
EMB_IDS = json.load(open(DATA / "emb_ids.json", encoding="utf-8"))
QUERIES = {q["запрос"]: q["id"] for q in csv.DictReader(open(DATA / "queries_onegin.csv", encoding="utf-8"))}
QUERIES.update({v: k for k, v in EMB_IDS["extra_onegin"].items()})
_bge = []


def _vector(query):
    """Вектор запроса: готовый для запросов выборки, иначе модель BGE-M3 из кэша."""
    if query in QUERIES:
        return QV[EMB_IDS["onegin_query_ids"].index(QUERIES[query])]
    if not _bge:
        from sentence_transformers import SentenceTransformer
        _bge.append(SentenceTransformer("BAAI/bge-m3", device="cpu"))
    return _bge[0].encode([query], normalize_embeddings=True)[0]


# ---------------------------------------------------------------- 1. инструменты
def search_words(query: str, k: int = 5):
    return [{"строфа": d, "первая строка": FIRST[d], "оценка": round(s, 2)} for d, s in IDX.bm25f(query, k=int(k))]


def search_vectors(query: str, k: int = 5):
    s = E @ _vector(query)
    return [{"строфа": IDS[i], "первая строка": FIRST[IDS[i]], "косинус": round(float(s[i]), 3)} for i in np.argsort(-s)[:int(k)]]


def graph_search(query: str, k: int = 10):
    res, tr = OG.search(query, k=int(k))
    out = {"узлы": [OG.label(n) for n in tr.get("узлы", [])],
           "строфы": [{"строфа": s, "первая строка": FIRST.get(s, "")} for s in res]}
    if tr.get("связь"):
        out["связь"] = OG.labels.get(tr["связь"], [tr["связь"]])[0]
        out["объект"] = tr["кандидаты"][0]["подпись"] if tr.get("кандидаты") else None
    return out


def get_stanza(stanza_id: str):
    return {"строфа": stanza_id, "текст": TEXT[stanza_id]}


# ---------------------------------------------------------------- 2. описания для модели
TOOLS = [
    {"type": "function", "function": {
        "name": "search_words",
        "description": ("Поиск по словам (BM25F) по 360 строфам «Евгения Онегина». На 16 запросах занятия 5 NDCG@10 = 0,69. "
                        "Находит цитаты и редкие слова. Пересказа своими словами не знает."),
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "search_vectors",
        "description": ("Поиск по смыслу (BGE-M3, косинус). На тех же 16 запросах NDCG@10 = 0,65. Находит события и описания "
                        "без общих слов. Плохо находит цитаты. Выдача не бывает пустой."),
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "graph_search",
        "description": ("Поиск по связям графа знаний: события романа, их причины и ответы на письма. Распознаёт связи «ответ на» "
                        "и «привело к». На вопросах о событиях с размеченными связями NDCG@10 от 0,69 до 1,0, в среднем по 16 "
                        "запросам 0,25: цитат и описаний в графе нет, для них вызывай search_words и search_vectors."),
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_stanza",
        "description": "Полный текст строфы по обозначению «глава.строфа», например 4.XII или 3.ПТ.",
        "parameters": {"type": "object", "properties": {"stanza_id": {"type": "string"}}, "required": ["stanza_id"]}}},
]
IMPL = {"search_words": search_words, "search_vectors": search_vectors, "graph_search": graph_search, "get_stanza": get_stanza}
SYSTEM = ("Ты помощник читателя «Евгения Онегина». Отвечай по-русски. Сначала вызови инструменты, затем отвечай только "
          "по их результатам. После каждого утверждения ставь номер строфы в квадратных скобках, например [4.XII].")


# ---------------------------------------------------------------- 3. верификатор
STANZA = re.compile(r"\[(\d\.(?:[IVXLC]+|ПТ|ПО))\]")


def check_citations(messages):
    """Каждая строфа из ответа должна встретиться в результатах инструментов этого протокола."""
    answer = messages[-1].get("content") or ""
    cited = list(dict.fromkeys(STANZA.findall(answer)))
    seen = set()
    for m in messages:
        if m["role"] == "tool":
            seen |= set(re.findall(r'"строфа": "([^"]+)"', m["content"]))
    ok = [c for c in cited if c in seen]; bad = [c for c in cited if c not in seen]
    verdict = "принят" if cited and not bad else "отклонён"
    return {"ссылок": len(cited), "подтверждены протоколом": ok, "нет в протоколе": bad, "вердикт": verdict}


# ---------------------------------------------------------------- 4. сценарии
SCENARIOS = {
    "ответ": ("Как Онегин ответил на письмо Татьяны?",
              [("search_vectors", {"query": "ответ Онегина на письмо Татьяны", "k": 3}),
               ("graph_search", {"query": "ответ Онегина на письмо Татьяны"}),
               ("get_stanza", {"stanza_id": "4.XII"})],
              "[запись ответа модели]\nОнегин ответил Татьяне при встрече в саду: «Вы ко мне писали, не отпирайтесь» [4.XII]. "
              "Его исповедь продолжается в строфах [4.XIII]–[4.XVI]."),
    "цепочка": ("Что привело к гибели Ленского?",
                [("graph_search", {"query": "Что привело к гибели Ленского", "k": 12})],
                "[запись ответа модели]\nНа именинах Татьяны [5.XXV] Онегин танцует с Ольгой [5.XLI], Ленский вызывает его "
                "на дуэль [6.IX], и на дуэли [6.XXIX] Ленский погибает [6.XXXI]."),
    "память": ("Как Онегин ответил на письмо Татьяны?",
               [("search_vectors", {"query": "ответ Онегина на письмо Татьяны", "k": 3})],
               "[запись ответа модели]\nТатьяна ждала ответа и не дождалась [3.XXXVI]. Онегин объяснился с ней в саду [4.XII]."),
}


def main():
    buf = io.StringIO()
    for name, (question, plan, answer) in SCENARIOS.items():
        with contextlib.redirect_stdout(buf):
            print(f"===== сценарий «{name}»: {question}")
            msgs = run_agent(question, scripted_llm(plan, answer), SYSTEM, TOOLS, IMPL)
            print("верификатор:", json.dumps(check_citations(msgs), ensure_ascii=False))
            print()
    text = buf.getvalue()
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs" / "agent_l7_заглушка.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

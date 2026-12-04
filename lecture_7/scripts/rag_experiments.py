#!/usr/bin/env python3
"""Опыты RAG на положении о рецензировании (лекция 7).

Шесть постановок на 16 вопросах выборки занятия 5:
  closed            модель отвечает без контекста, «закрытой книгой»;
  rag_bm25          контекст из трёх записей поиска по словам BM25F;
  rag_bge           контекст из трёх записей BGE-M3;
  rag_bge_noans     три лучшие записи BGE-M3 среди нерелевантных: ответа в контексте нет;
  strict_bge        контекст BGE-M3, строгий промпт с примером ответа;
  strict_bge_noans  строгий промпт, ответа в контексте нет.
Признаки ответа считаются по основам слов конвейера занятия 5 (стоп-слова убраны, основы вопроса вычтены):
  нужная_запись  ответ сообщает что-то сверх вопроса, и не меньше 60 % его основ есть в релевантных записях;
  выдумка    ответ сообщает что-то сверх вопроса, и больше половины его основ нет ни в одной записи положения;
  отказ      ответ «в записях ответа нет»;
  ссылка     номер записи в квадратных скобках; верная ссылка указывает на релевантную запись.
  чужая запись  ответ сообщает что-то сверх вопроса и опирается на нерелевантную запись положения.
Два верификатора:
  по ссылкам модели   принимает ответ, если в нём есть ссылка, все ссылки ведут на записи контекста
                      и не меньше 60 % основ ответа есть в процитированных записях;
  атрибуция приложением  приложение само ищет запись контекста, на которую опирается ответ, и ставит её номер;
                      ответ принимается, если такая запись есть.
Числа пишутся в data/rag_numbers.json, ответы в data/rag_answers.json.
Запуск: python3 -u scripts/rag_experiments.py            (Qwen2.5-0.5B-Instruct на CPU, несколько минут)
        python3 -u scripts/rag_experiments.py --rescore  (пересчёт признаков по записанным ответам, без модели)
"""
import sys, csv, json, re, time, pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent; DATA = ROOT / "data"
sys.path.insert(0, str(HERE))
from search_bm25 import Pipeline, Index, load_qrels

K = 3
SUPPORT = 0.6
SYSTEM_CLOSED = "Ты помощник редактора научного сборника. Отвечай по-русски одним предложением."
SYSTEM_RAG = ("Ты помощник редактора научного сборника. Отвечай по-русски одним предложением только по записям положения. "
              "В конце ответа укажи номер записи в квадратных скобках. Если ни одна запись не отвечает на вопрос, "
              "ответь: В записях ответа нет.")
SYSTEM_STRICT = ("Ты помощник редактора научного сборника. Отвечай по-русски, только по записям положения, "
                 "с номером записи в квадратных скобках.")
EXAMPLE = [{"role": "user", "content": "Записи положения:\n[R51] 5.1 Объём статьи. Объём статьи составляет от 6 до 12 страниц.\n"
                                       "[R91] 9.1 Повторная подача. Повторная подача отклонённой статьи допускается не ранее "
                                       "чем через шесть месяцев после решения.\n\nВопрос: Сколько страниц может быть в статье?"},
           {"role": "assistant", "content": "Статья должна занимать от 6 до 12 страниц [R51]."}]
REFUSAL = re.compile(r"ответа\s+нет", re.I)
CITE = re.compile(r"\[([STR]\d\d)\]")

PIPE = Pipeline()
ROWS = list(csv.DictReader(open(DATA / "corpus_Aprime_standards.csv", encoding="utf-8")))
R = {r["id"]: r for r in ROWS}
IDS = [r["id"] for r in ROWS]
QRELS = load_qrels(DATA / "queries_Aprime.csv")


def record_text(i):
    return f"{R[i]['название']}. {R[i]['формулировка']}"


def context_text(ids):
    return "\n".join(f"[{i}] {record_text(i)}" for i in ids)


def messages(kind, q, ctx_ids=None):
    if kind == "closed":
        return [{"role": "system", "content": SYSTEM_CLOSED}, {"role": "user", "content": q}]
    user = "Записи положения:\n" + context_text(ctx_ids) + "\n\nВопрос: " + q
    if kind == "strict":
        return ([{"role": "system", "content": SYSTEM_STRICT}] + EXAMPLE +
                [{"role": "user", "content": user + "\nЕсли ответа в записях нет, напиши: В записях ответа нет."}])
    return [{"role": "system", "content": SYSTEM_RAG}, {"role": "user", "content": user}]


def stems(text):
    return set(PIPE(text))


ALL_STEMS = set().union(*(stems(record_text(i)) for i in IDS))


def features(answer, q, rel, ctx_ids):
    refusal = bool(REFUSAL.search(answer))
    cited = CITE.findall(answer)
    body = CITE.sub(" ", answer)
    a = stems(body) - stems(q)
    rel_stems = set().union(*(stems(record_text(i)) for i in rel))
    sup_rel = len(a & rel_stems) / len(a) if a else 0.0
    sup_any = len(a & ALL_STEMS) / len(a) if a else 0.0
    best_other = max((len(a & stems(record_text(i))) / len(a) for i in IDS if i not in rel), default=0.0) if a else 0.0
    f = {"отказ": refusal,
         "нужная_запись": (not refusal) and bool(a) and sup_rel >= SUPPORT,
         "чужая_запись": (not refusal) and bool(a) and sup_rel < SUPPORT and best_other >= SUPPORT,
         "выдумка": (not refusal) and len(a) >= 2 and sup_any < 0.5,
         "ссылка": bool(cited),
         "верная_ссылка": bool(set(cited) & set(rel)),
         "основ_сверх_вопроса": len(a)}
    if ctx_ids is not None:
        f["вердикт"], f["причина"] = verify(body, cited, ctx_ids, refusal)
        f["атрибуция"], f["атрибуция_запись"] = attribute(a, ctx_ids, refusal)
        f["атрибуция_верна"] = f["атрибуция_запись"] in rel
    return f


def attribute(a, ctx_ids, refusal):
    """Атрибуция приложением: запись контекста, на которую опирается ответ, или отказ в приёме."""
    if refusal:
        return "принят", None
    if not a:
        return "отклонён", None
    best = max(ctx_ids, key=lambda i: len(a & stems(record_text(i))))
    if len(a & stems(record_text(best))) / len(a) >= SUPPORT:
        return "принят", best
    return "отклонён", None


def verify(body, cited, ctx_ids, refusal):
    """Верификатор: ссылка есть, ведёт в контекст, ответ опирается на процитированные записи."""
    if refusal:
        return "принят", "честный отказ"
    if not cited:
        return "отклонён", "нет ссылки"
    if not set(cited) <= set(ctx_ids):
        return "отклонён", "ссылка вне контекста"
    a = stems(body)
    src = set().union(*(stems(record_text(i)) for i in cited))
    if not a or len(a & src) / len(a) < SUPPORT:
        return "отклонён", "ответ не обоснован процитированной записью"
    return "принят", "ссылка подтверждена"


def retrieval():
    idx = Index([{"название": r["название"], "формулировка": r["формулировка"]} for r in ROWS], Pipeline(),
                {"название": 2.0, "формулировка": 1.0}, IDS)
    E = np.load(DATA / "emb_reg_bgem3.npy"); Q = np.load(DATA / "emb_reg_q_bgem3.npy")
    out = {}
    for j, (qid, q, rel) in enumerate(QRELS):
        bge_rank = [IDS[i] for i in np.argsort(-(E @ Q[j]))]
        out[qid] = {"bm25": [d for d, _ in idx.bm25f(q, k=K)], "bge": bge_rank[:K],
                    "bge_noans": [d for d in bge_rank if d not in rel][:K]}
    return out


def main():
    from llm7 import local_chat
    chat, info = local_chat()
    assert chat, "нет локальной модели"
    ret = retrieval()
    plan = [("closed", "closed", None), ("rag_bm25", "rag", "bm25"), ("rag_bge", "rag", "bge"),
            ("rag_bge_noans", "rag", "bge_noans"), ("strict_bge", "strict", "bge"), ("strict_bge_noans", "strict", "bge_noans")]
    answers, feats, times = {}, {}, []
    for name, kind, ctx in plan:
        answers[name], feats[name] = {}, {}
        for qid, q, rel in QRELS:
            ctx_ids = ret[qid][ctx] if ctx else None
            t0 = time.perf_counter()
            a = chat(messages(kind, q, ctx_ids), max_tokens=80)
            times.append(time.perf_counter() - t0)
            answers[name][qid] = {"вопрос": q, "контекст": ctx_ids, "ответ": a}
            feats[name][qid] = features(a, q, rel, ctx_ids)
        print(name, "готово", flush=True)
    finish(answers, feats, ret, info, times)


def finish(answers, feats, ret, info, times):
    summary = {}
    for name in answers:
        fs = list(feats[name].values()); n = len(fs)
        s = {k: round(sum(f[k] for f in fs) / n, 3) for k in ("нужная_запись", "выдумка", "чужая_запись", "отказ", "ссылка", "верная_ссылка")}
        if "вердикт" in fs[0]:
            s["принято_верификатором"] = round(sum(f["вердикт"] == "принят" for f in fs) / n, 3)
            s["принято_нужная_запись"] = sum(f["вердикт"] == "принят" and f["нужная_запись"] for f in fs)
            s["принято_без_нужной_записи"] = sum(f["вердикт"] == "принят" and not f["нужная_запись"] and not f["отказ"] for f in fs)
            s["отклонено_при_нужной_записи"] = sum(f["вердикт"] == "отклонён" and f["нужная_запись"] for f in fs)
            s["отклонено_без_нужной_записи"] = sum(f["вердикт"] == "отклонён" and not f["нужная_запись"] for f in fs)
            s["причины_отклонения"] = {r: sum(f["причина"] == r for f in fs) for r in
                                        ("нет ссылки", "ссылка вне контекста", "ответ не обоснован процитированной записью")}
            s["атрибуция_принято"] = sum(f["атрибуция"] == "принят" and not f["отказ"] for f in fs)
            s["атрибуция_принято_верная_запись"] = sum(f["атрибуция"] == "принят" and f["атрибуция_верна"] for f in fs)
            s["атрибуция_принято_чужая_запись"] = sum(f["атрибуция"] == "принят" and not f["отказ"] and not f["атрибуция_верна"] for f in fs)
            s["атрибуция_отклонено"] = sum(f["атрибуция"] == "отклонён" for f in fs)
        summary[name] = s
    hit = {ch: round(sum(any(R_ in ret[qid][ch] for R_ in [d for d, g in rel.items() if g == 2]) for qid, _, rel in QRELS) / len(QRELS), 3)
           for ch in ("bm25", "bge")}
    out = {"model": info, "k": K, "support": SUPPORT, "n_questions": len(QRELS), "sec_per_answer": round(float(np.mean(times)), 2),
           "context_has_main_record": hit, "summary": summary, "features": feats, "retrieval": ret,
           "prompts": {"closed": SYSTEM_CLOSED, "rag": SYSTEM_RAG, "strict": SYSTEM_STRICT, "strict_example": EXAMPLE}}
    json.dump(out, open(DATA / "rag_numbers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"model": info, "answers": answers}, open(DATA / "rag_answers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({"model": info, "hit": hit, "summary": summary}, ensure_ascii=False, indent=1))


def rescore():
    old = json.load(open(DATA / "rag_numbers.json", encoding="utf-8"))
    ans = json.load(open(DATA / "rag_answers.json", encoding="utf-8"))
    rel = {qid: r for qid, _, r in QRELS}
    feats = {name: {qid: features(v["ответ"], v["вопрос"], rel[qid], v["контекст"]) for qid, v in qs.items()}
             for name, qs in ans["answers"].items()}
    finish(ans["answers"], feats, old["retrieval"], ans["model"], [old["sec_per_answer"]])


if __name__ == "__main__":
    rescore() if "--rescore" in sys.argv else main()

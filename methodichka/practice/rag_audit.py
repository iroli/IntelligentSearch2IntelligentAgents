"""Пересчёт оценок ответов из занятий 7 и 8, проверка источников по протоколу."""
from collections import Counter
from functools import lru_cache
import re
from statistics import fmean

from fusion import MAIN, channels, dataset, merge, qa_rows, read
from retrieval import analyse, ids

RECORD = re.compile(r"\[([STR]\d\d)\]")
REFUSAL = re.compile(r"ответа\s+нет|не\s+имеет\s+ответа|не\s+назван|не\s+указ|не\s+упомина", re.I)


@lru_cache(maxsize=4096)
def stems(text):
    return frozenset(analyse(text))


def attribute(residue, documents, context):
    """Возвращаем адрес лишь для непустого ответа, не учитывая повтор вопроса."""
    if not residue or not context:
        return None
    scores = {d: len(residue & stems(documents[d]))/len(residue) for d in context}
    best = max(scores, key=scores.get)
    return best if scores[best] >= .6 else None


def review():
    docs, questions, runs = dataset("reg")
    fragments = {d: stems(t) for d, t in docs.items()}
    corpus = frozenset.union(*fragments.values())
    rows = {}
    for kind, items in read("rag_answers.json")["answers"].items():
        table = {}
        for qid, record in items.items():
            text, relevant = questions[qid]
            body, context = record["ответ"], record["контекст"]
            source = MAIN[0] if kind == "rag_bm25" else MAIN[1]
            listing = ids(runs[source][qid])
            if kind.endswith("noans"):
                listing = [d for d in listing if d not in relevant]
            if record["вопрос"] != text or context != (None if kind == "closed" else listing[:3]):
                raise ValueError(f"Проверьте текст и порядок при {kind} {qid}")
            refused = bool(re.search(r"ответа\s+нет", body, re.I))
            words = stems(RECORD.sub(" ", body)) - stems(text)
            gold = frozenset.union(*(fragments[d] for d in relevant))

            def share(s):
                return len(s & words)/len(words) if words else 0.

            if refused:
                outcome = "отказ"
            elif share(gold) >= .6:
                outcome = "эталон"
            elif max(share(v) for d, v in fragments.items() if d not in relevant) >= .6:
                outcome = "иная"
            elif len(words) >= 2 and share(corpus) < .5:
                outcome = "выдумка"
            else:
                outcome = "остаток"
            assigned = None if refused else attribute(words, docs, context)
            table[qid] = dict(outcome=outcome, words=sorted(words), document=assigned,
                              right=assigned in relevant, cited=RECORD.findall(body), answer=body)
        rows[kind] = table
    return rows


def citations(text, evidence, known):
    """Проверка замкнутого формата [адрес] над результатами успешных вызовов.
    Список evidence содержит только реально выданные адреса, не аргументы запроса.
    Ответ без ссылок, повреждённые скобки и неизвестные адреса отклоняются.
    """
    pattern = r"\[([^\[\]]*)\]"
    rest = re.sub(pattern, " ", text)
    found = re.findall(pattern, text)
    if "[" in rest or "]" in rest:
        return False, "скобки"
    if not found:
        return False, "нет ссылок"
    if any(s not in known for s in found):
        return False, "неизвестный адрес"
    if not set(found) <= set(evidence):
        return False, "нет в выдаче"
    return True, "адреса проверены"


def context_scores(context, grades):
    """CP по местам попаданий в списке и полнота по документам. Повторов нет."""
    relevant = {d for d in grades if grades[d] > 0}
    if len(context) != len(set(context)) or not relevant:
        raise ValueError("Нужен список без повторов и непустая разметка")
    terms = []
    for rank, d in enumerate(context, 1):
        if d in relevant:
            terms.append((len(terms)+1)/rank)
    return (fmean(terms) if terms else 0., len(terms)/len(relevant))


def key_check(answer, pattern):
    body = re.sub(r"\[\d\.[^\]]+\]", " ", answer).strip()
    refused = bool(REFUSAL.search(body))
    return (refused if not pattern else not refused and bool(re.search(pattern, body.lower()))), refused


def answers():
    records = read("rag8_numbers.json")
    docs, questions, runs = dataset("qa")
    rows = qa_rows()
    for method, items in records["по_вопросам"].items():
        score, correct, supported, errors, mismatches = [], [], [], Counter(), []
        for item in items:
            q, answer, context = item["вопрос"], item["ответ"], item["контекст"]
            text, grades = questions[q]
            if method in runs:
                expected = ids(runs[method][q][:3])
            elif method in ("RRF", "оценки"):
                mode = "rrf" if method == "RRF" else "minmax"
                expected = ids(merge(channels(runs, q, MAIN[:2]), mode))[:3]
            elif method == "нужные":
                expected = list(grades)[:3]
            else:
                expected = None  # два списка после совместного кодирования проверяет ch09.py
            if expected is not None and context != expected:
                raise ValueError(f"Изменение порядка контекста {q}, {method}")
            cp, cr = context_scores(context, grades)
            if (abs(cp-item["точность_контекста"]) > .00051 or abs(cr-item["полнота_контекста"]) > .00051
                    or bool(cr) != item["нужная_в_контексте"]):
                raise ValueError(f"Оценки контекста {q}, {method}")
            score.append((cp, cr))
            right, refused = key_check(answer, rows[q]["ключ"])
            if (right, refused) != (item["верно"], item["отказ"]):
                mismatches.append((q, "ключ", right, refused))
            correct.append(int(right))
            if refused:
                errors["отказ"] += 1
            else:
                addr = item["обоснование"]
                if addr is not None and addr not in context:
                    raise ValueError("Адреса в журнале нет среди источников")
                candidate = attribute(stems(answer)-stems(text), docs, context)
                if candidate != addr:
                    mismatches.append((q, "опора", candidate, addr))
                supported.append(int(addr is not None))
                errors["верно" if right else "ответ" if cr else "поиск"] += 1
        results = [round(fmean(col), 3) for col in zip(*score)]
        results += [round(fmean(supported), 3), *[errors[x] for x in ("верно", "ответ", "поиск", "отказ")]]
        yield method, results, mismatches


if __name__ == "__main__":
    for name, data in review().items():
        stats = Counter(row["outcome"] for row in data.values())
        have = [r for r in data.values() if r["document"]]
        print(name, dict(stats), "назначено", len(have), "нужных", sum(r["right"] for r in have),
              "номеров в ответах", sum(bool(r["cited"]) for r in data.values()))
    for method, stats, diff in answers():
        print(method, stats, "расхождения с разметкой", diff)

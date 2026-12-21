"""Проверка выбора способа поиска без текущего запроса, по примеру extra8.py."""
from collections import Counter
from statistics import fmean
import re

from agent_tokens import read
from fusion import dataset, channels, MAIN, merge, qa_rows, DATASETS
from retrieval import ids, ndcg

STARTS = re.compile(r"^(кто|что|где|когда|как|какой|какая|какие|какое|каких|каким|сколько|чей|чья|чьё|чьи|куда|откуда|"
                    r"почему|зачем|может|можно|нужно|должен|должна|есть ли|ли)\b", re.I)


def group(text, found):
    if found:
        return "граф нашёл узел"
    line = text.strip()
    if STARTS.match(line) or line.endswith("?"):
        return "вопрос"
    return "короткий запрос" if len(line.split()) <= 3 else "длинная фраза"


def methods(parts):
    choices = dict(parts)
    for tail, subset in [("всех", parts), ("слов и векторов", {k: parts[k] for k in MAIN[:2]})]:
        choices["RRF "+tail] = merge(subset)
        choices["оценки "+tail] = merge(subset, "minmax")
    return choices


def select(scores, types, q, allowed):
    others = [x for x in scores if x != q]
    same = [x for x in others if types[x] == types[q]]
    pool = same or others
    if not pool:
        raise ValueError("Нет других запросов")
    return max(allowed, key=lambda m: fmean(scores[x][m] for x in pool))


def trial(name, verbose=False):
    _, questions, runs = dataset(name)
    record = read("extra_numbers")["маршрутизатор"][name]
    scores, types = {}, {}
    for q, (text, grades) in questions.items():
        parts = channels(runs, q)
        types[q] = group(text, bool(parts.get("граф")))
        scores[q] = {c: ndcg(ids(v), grades, 10) for c, v in methods(parts).items()}
    base = tuple(parts)
    all_names = tuple(scores[q])
    groups = Counter(types.values())
    def mean(values):
        return round(fmean(values), 3)
    assert dict(groups) == record["типы"] and types == record["тип_запроса"]
    fixed = {m: mean(row[m] for row in scores.values()) for m in all_names}
    by_type = {t: {m: mean(row[m] for q, row in scores.items() if types[q] == t) for m in all_names}
               for t in groups}
    assert fixed == record["способы"] and by_type == record["качество_по_типам"]
    selected = {q: select(scores, types, q, all_names) for q in scores}
    assert selected == record["выбор"]
    result = mean(v[selected[q]] for q, v in scores.items())
    upper = mean(max(row.values()) for row in scores.values())
    assert upper == record["лучший_способ_на_запросе"]
    assert result == record["маршрутизатор_без_одного_запроса"]
    plain = mean(v[select(scores, types, q, base)] for q, v in scores.items())
    ceiling = mean(max(row[k] for k in base) for row in scores.values())
    print(name, "один и тот же способ", max(fixed.values()), "по типу", result,
          "после чтения ключа", upper, "только исходные каналы", plain, ceiling)
    if name == "qa":
        fact = mean(v["граф"] for q, v in scores.items() if qa_rows()[q]["вид"] == "факт")
        print("Граф для вопросов о фактах", fact, "для всех вопросов", fixed["граф"])
    if verbose:
        for q, values in scores.items():
            print(q, types[q], selected[q], round(values[selected[q]], 3), questions[q][0])
    return result, upper, plain, ceiling


if __name__ == "__main__":
    for sample in DATASETS:
        trial(sample, True)

"""Сравнить два запуска и пересчитать показатели занятия без ключей, библиотек и генерации."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import re
from statistics import fmean

from agent_checks import (ACCEPT, REJECT, REFUSE, EDITOR, NO_DATA, LABEL, BRACKETS,
                          normalize, original_ids, original_cited, parse, verify)
from agent_tokens import read, ROOT
from fusion import qa_rows
from local_llm import fingerprint
from retrieval import analyse, load


def key_for(domain):
    if domain == EDITOR:
        return {k: (q, set(grades), None) for k, (q, grades) in load()[1].items()}
    return {k: (item["вопрос"], set(item["строфы"].split(";")), item["ключ"])
            for k, item in qa_rows().items()}


def semantic_record(record):
    """Порядок вызовов, функции, разобранные аргументы и результаты, текст и решение.
    Смена служебных идентификаторов, времени работы и порядка свойств JSON допустима.
    """
    events, answer = parse(record["messages"])
    acts = [{k: v for k, v in asdict(e).items() if k != "key"} for e in events]
    groups = [[c["function"]["name"] for c in m["tool_calls"]]
              for m in record["messages"] if m.get("tool_calls")]
    return dict(question=record["вопрос"], actions=acts, groups=groups, answer=answer,
                verdict=record["проверка"], system=record["messages"][0]["content"])


def compare(left, right):
    equal, total = 0, 0
    for domain in (EDITOR, "onegin"):
        for key in key_for(domain):
            a, b = read(key, left), read(key, right)
            total += 1
            if semantic_record(a) == semantic_record(b):
                equal += 1
            else:
                print("Различается", key)
    print("Совпало после разбора вызовов", equal, "из", total)
    return equal


def plans(folder, reference=None):
    """Отдельный протокол для каждого из девяти заданных планов занятия 9."""
    counts = Counter()
    equal = 0
    for domain, total in ((EDITOR, 6), ("onegin", 3)):
        for index in range(1, total + 1):
            key = f"{domain}-{index}"
            row = read(key, folder)
            if row["агент"] != domain or row["модель"] != "план":
                raise ValueError(f"{key} не относится к планам {domain}")
            if row["вопрос"] != row["messages"][1]["content"]:
                raise ValueError(f"{key} изменился вопрос")
            result = semantic_record(row)
            expected = row["проверка"]
            if baseline(row) != (expected["итог"], expected["ссылки"]):
                raise ValueError(f"{key} не подтверждено решение проверяющего")
            counts[expected["итог"]] += 1
            print(key, row["сценарий"], len(result["actions"]), expected["итог"])
            if reference is not None:
                other = read(key, reference)
                if row["сценарий"] == other["сценарий"] and result == semantic_record(other):
                    equal += 1
                else:
                    print("Различается", key)
    print("Заданные планы", dict(counts))
    if reference is not None:
        print("Совпало после разбора вызовов", equal, "из", sum(counts.values()))
    return counts, equal


def check_inputs(record, settings, tools, *, plain=False):
    """Напоминания tools_first включены в расход, но не хранятся в основном списке сообщений."""
    messages = record["messages"]
    requests = record["requests" if plain else "запросы"]
    positions = [k for k, v in enumerate(messages) if v["role"] == "assistant"]
    reminders = [x for x in requests if "extra" in x]
    assert len(reminders) <= 2
    assert len(requests) == len(positions)+len(reminders)
    for i, r in enumerate(reminders, 1):
        assert r is requests[i] and len(r["extra"]) == 2*i
        assert [m["role"] for m in r["extra"]] == ["assistant", "user"]*i
        assert r["extra"][:-2] == requests[i-1].get("extra", [])
    for j, item in enumerate(requests):
        pos = positions[max(0, j-len(reminders))]
        history = []
        for message in messages[:pos] + item.get("extra", []):
            entry = {"role": message["role"], "content": message.get("content") or ""}
            for k in ("tool_calls", "tool_call_id"):
                if message.get(k):
                    entry[k] = message[k]
            history.append(entry)
        payload = {k: settings[k] for k in ("model", "temperature", "max_tokens", "seed", "reasoning_effort")}
        payload["temperature"] = float(settings["temperature"])
        payload["messages"] = history
        if not plain:
            payload.update(tools=tools, tool_choice="auto")
        assert len(history) == item["length"]
        assert fingerprint(payload) == item["in"], (record.get("вопрос"), j)
    if not plain:
        usage = record["расход"]
        assert len(requests) == usage["вызовов модели"] == len(record["расход по шагам"])
        for k in ("токенов запроса", "токенов ответа"):
            assert sum(r[k] for r in record["расход по шагам"]) == usage[k]
    return len(reminders)


def baseline(record):
    """Независимый пересчёт решения verify.py на конкретных протоколах с одной строкой решения."""
    domain = record["агент"]
    messages = record["messages"]
    events, answer = parse(messages)
    text = answer or ""
    keys = original_cited(text, domain)
    if NO_DATA.search(text) and not keys:
        return REFUSE, keys
    raw = [json.dumps(e.result, ensure_ascii=False) for e in events if e.name != "verify_answer"]
    available = {d for item in raw for d in original_ids(item, domain)}
    verdict = ACCEPT if keys and set(keys) <= available else REJECT
    if domain == EDITOR:
        match = re.search(LABEL+r"\s*([^\n]*)", text, re.I)
        if match or "готовых к решению статей нет" in text.casefold():
            said = set(re.findall(r"P\d", normalize(match[1]))) if match else set()
            ready = bad = None
            for e in events:
                if e.name == "ready_articles" and e.success:
                    ready = set(e.result["готовы"])
                if e.name == "validate_data" and e.success:
                    bad = set(e.result["статьи_с_нарушениями"])
            if ready is None or bad is None or said != ready-bad:
                verdict = REJECT
    return verdict, keys


def coverage(text, messages, domain):
    """Словарная опора по полным записям корпуса и результатам, в которых упомянут хотя бы один из адресов."""
    docs = load("review" if domain == EDITOR else "onegin")[0]
    refs = original_cited(text, domain)
    primary = []
    for key in refs:
        if key in docs:
            primary.append(". ".join(docs[key].values()) if domain == EDITOR else docs[key]["текст"])
    raw = [m["content"] for m in messages if m["role"] == "tool"]
    supporting = primary + [t for t in raw if set(refs) & set(original_ids(t, domain))]
    words = set(analyse(BRACKETS.sub(" ", text))) if refs else set()
    return len(words & set(analyse(" ".join(supporting)))), len(words)


def metrics(domain, folder=ROOT):
    settings = read("conditions", folder)
    tools = read(domain+"-tools", folder)
    check_inputs(read("plain-"+domain, folder), settings, tools, plain=True)
    rows = []
    operations = Counter()
    counts = Counter()
    for k, (q, gold, pattern) in key_for(domain).items():
        r = read(k, folder)
        m = r["messages"]
        assert r["вопрос"] == q == m[1]["content"] and r["агент"] == domain
        assert r["модель"] == settings["model"]
        counts["напоминания"] += check_inputs(r, settings, tools)
        events, answer = parse(m)
        operations.update(e.name for e in events)
        counts["ошибки функций"] += sum(not e.success for e in events)
        counts["нет финала"] += answer is None
        status, keys = baseline(r)
        assert (status, keys) == (r["проверка"]["итог"], r["проверка"]["ссылки"])
        predicted = set(keys)
        overlap = len(predicted & gold)
        key = ((status == REFUSE) if not pattern else
               bool(status != REFUSE and re.search(pattern, (answer or "").casefold())))
        counts[status] += 1
        counts["попадания"] += bool(overlap)
        counts["проверка адресов и формата"] += verify(m, domain, k == "q01")["итог"] == ACCEPT
        if pattern is not None:
            counts["ключ"] += key
        for name in ["вызовов модели", "токенов запроса", "токенов ответа", "секунд"]:
            counts[name] += r["расход"][name]
        counts["секунд всего"] += r["секунд всего"]
        rows.append((round(overlap/len(gold), 3), round(overlap/len(predicted), 3) if predicted else 0))
    for key in ["секунд", "секунд всего"]:
        counts[key] = round(counts[key], 3)
    quality = tuple(fmean(col) for col in zip(*rows))
    print(domain, dict(counts), "полнота, точность", quality)
    print("Обращения", dict(operations))
    return counts, operations, quality


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=ROOT)
    p.add_argument("--compare", type=Path)
    p.add_argument("--plans", action="store_true", help="девять заданных планов вместо двух серий с моделью")
    a = p.parse_args()
    if not __debug__:
        p.error("Запустите проверку без флага -O")
    try:
        if a.plans:
            plans(a.records, a.compare)
        elif not (a.records / "conditions.json").exists():
            p.error("Нет условий опыта с моделью. Для заданных планов укажите --plans")
        else:
            for d in (EDITOR, "onegin"):
                metrics(d, a.records)
            if a.compare:
                compare(a.records, a.compare)
    except (ValueError, OSError, KeyError, IndexError) as exc:
        p.error(str(exc))

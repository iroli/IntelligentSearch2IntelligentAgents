"""Правила зачёта. Проверка ведомости и двух протоколов локального агента."""
from collections import defaultdict
from datetime import date
import re
import json

from ch01 import DATA, rows, layers, bm25

CREDIT = DATA / "credit"
TASKS = {"зад1", "зад2", "зад3", "зад4"}
GROUP = {"Аня", "Боря", "Вика", "Гоша", "Даша"}  # Независимый список для учебного примера.


def statements():
    return {r["id"]: r for r in rows("credit/corpus.csv")}


def dependencies():
    return {k: set(filter(None, r["зависит_от"].split(";"))) for k, r in statements().items()}


def register():
    return rows("credit/vedomost.csv")


def day(text):
    value = date.fromisoformat(text)
    if value.isoformat() != text:
        raise ValueError("ожидается дата ГГГГ-ММ-ДД")
    return value


def validated(entries):
    """Проверка входа до вычисления зачёта по правилам вымышленного курса."""
    work = defaultdict(dict)
    for r in entries:
        name, task = r["студент"], r["задание"]
        if not name or task not in TASKS or task in work[name]:
            raise ValueError("неизвестное или повторное задание")
        due = day(r["срок"])
        if bool(r["сдано"]) != bool(r["балл"]):
            raise ValueError("дата и балл заполняются вместе")
        if r["сдано"]:
            sent = day(r["сдано"])
            points = int(r["балл"])
            if not 0 <= points <= 25:
                raise ValueError("проверьте шкалу")
            work[name][task] = (sent <= due, points)
        else:
            work[name][task] = None
    if set(work) != GROUP or any(set(row) != TASKS for row in work.values()):
        raise ValueError("неполная ведомость")
    return work


def check_rules(entries):
    result = {}
    for name, row in validated(entries).items():
        submitted = [x for x in row.values() if x is not None]
        points = sum(p for _, p in submitted)
        ok = {"3.1": len(submitted) >= 3, "3.2": all(t for t, _ in submitted), "3.3": points >= 60}
        result[name] = (len(submitted), points, tuple(k for k in ok if not ok[k]))
    return result


def accepted(result):
    return sorted(k for k, (_, _, failed) in result.items() if not failed)


def recorded_rules(messages):
    # Не доверяем слову «проверено». Находим запрос по имени, результат по номеру.
    calls = set()
    for msg in messages:
        if msg["role"] == "assistant":
            for call in msg.get("tool_calls", []):
                f = call["function"]
                if f["name"] == "check_rules" and json.loads(f["arguments"]) == {}:
                    calls.add(call["id"])
        if msg["role"] == "tool" and msg["tool_call_id"] in calls:
            return json.loads(msg["content"])
    return None


def run():
    g = dependencies()
    assert len(g) == 12 and sum(map(len, g.values())) == 23
    assert sum(bool(v) for v in g.values()) == 11
    levels = list(layers(g, "R34"))
    assert levels == [["R31", "R32", "R33", "S3", "T5"], ["S1", "S2", "T1", "T2", "T3", "T4"]]
    terms = set().union(*layers(g, "R33")) & {x for x in g if x.startswith("T")}
    assert terms == {"T1", "T2", "T4"}
    docs = {k: r["название"] + ". " + r["формулировка"] for k, r in statements().items()}
    assert bm25(docs, "опоздание") == []
    assert bm25(docs, "Кто получает зачёт?")[0][0] == "S3"
    print("Зависимости R34 по слоям", levels)
    data = register()
    result = check_rules(data)
    assert result == {"Аня": (4, 81, ()), "Боря": (3, 63, ()), "Вика": (4, 92, ("3.2",)),
                      "Гоша": (2, 45, ("3.1", "3.3")), "Даша": (3, 53, ("3.3",))}
    assert accepted(result) == ["Аня", "Боря"]
    assert sum(n for n, _, _ in result.values()) == 16
    for k, r in result.items():
        print(k, *r)
    fixed = [dict(r, сдано=r["срок"]) if r["студент"] == "Вика" and r["задание"] == "зад2"
             else r for r in data]
    assert accepted(check_rules(fixed)) == ["Аня", "Боря", "Вика"]
    assert check_rules(fixed)["Вика"] == (4, 92, ())
    border = [dict(r) for r in data]
    for r in border:
        if r["студент"] == "Боря" and r["задание"] == "зад3":
            r.update(сдано=r["срок"])
        if r["студент"] == "Боря" and r["сдано"]:
            r.update(балл="20")
    assert check_rules(border)["Боря"] == (3, 60, ())
    late = [dict(r, сдано="2026-10-14") if r["студент"] == "Боря" and r["задание"] == "зад3"
            else r for r in border]
    assert check_rules(late)["Боря"] == (3, 60, ("3.2",))
    for bad in [data + [data[0]], data[:-1], data[:-4], [dict(data[0], балл="26")] + data[1:],
                [dict(data[0], сдано="2026-09-31")] + data[1:],
                [dict(data[0], сдано="20260914")] + data[1:],
                [dict(data[0], сдано="")] + data[1:]]:
        try:
            check_rules(bad)
        except ValueError:
            continue
        raise AssertionError("пропущена ошибка ведомости")

    a, b = json.loads((CREDIT / "agent.json").read_text(encoding="utf-8"))
    assert "check_rules" in a["messages"][-1]["content"]
    assert recorded_rules(a["messages"]) is None
    returned = recorded_rules(b["messages"])
    assert sorted(r["студент"] for r in returned if r["зачёт"] == "да") == accepted(result)
    assert len(returned) == len(result) and {row["студент"] for row in returned} == GROUP
    for row in returned:
        n, score, errors = result[row["студент"]]
        assert (row["сдано заданий"], row["сумма баллов"]) == (n, score)
        assert row["зачёт"] == ("нет" if errors else "да")
        assert tuple(re.findall(r"\b3\.[123]\b", row["причина"])) == errors
    print("Протокол 1 содержит метку без вызова. В протоколе 2 итог ведомости подтверждён.")
    print("Оцените самостоятельно подписи в ответе", b["messages"][-1]["content"])

"""Цикл, выбор функции, независимая проверка и исправление."""
from copy import deepcopy
from datetime import date, timedelta
import json

from agent_credit import CASES, NO_DATA, checker, exercise, register
from agent_eval import baseline, parse
from agent_live import study
from agent_loop import batch, scripted
from agent_routes import trial
from agent_tokens import read
from ch01 import journal
from claims_demo import answers_in, edges, decide, YES, NO, UNKNOWN
from fusion import channels, dataset, merge, ids, position
from next_token import repeat, probability


def states():
    """Состояния после передачи сведений, включая последний доступный шаг."""
    event = {"ответ": {"допуск", "возврат"}, "возврат": {"новый ответ", "запрос"},
             "новый ответ": {"допуск", "остановка"}, "запрос": {"остановка"},
             "допуск": set(), "остановка": set()}
    # Обе ветви после первого ответа содержат результат проверки.
    # Есть хотя бы один результат проверки, в том числе при исчерпании попыток.
    checked = {"допуск", "возврат", "новый ответ", "запрос", "остановка"}
    ready = {"допуск"}
    def box(s, p):
        return all(t in p for t in event[s])
    def diamond(s, p):
        return any(t in p for t in event[s])
    assert box("ответ", checked) and diamond("ответ", ready) and not box("ответ", ready)
    assert box("допуск", set()) and not diamond("допуск", ready)
    assert not diamond("возврат", ready)
    assert diamond("возврат", {s for s in event if diamond(s, ready)})
    # Повторная проверка обязательно отклоняет текст.
    event["новый ответ"].remove("допуск")
    assert event["новый ответ"] == {"остановка"} and box("новый ответ", checked)
    assert not diamond("возврат", {s for s in event if diamond(s, ready)})
    # Ещё один вариант отдаёт первый ответ сразу.
    event["без проверки"] = set()
    event["ответ"].add("без проверки")
    assert not box("ответ", checked) and diamond("ответ", ready)
    print("На первом разветвлении проверка обязательна, допуск возможен.")


def recorded():
    original = read("protocols_numbers")
    rows = original["прогоны"]
    assert len(rows) == 7 and sum("yandexgpt-5.1" in v["модель"] for v in rows.values()) == 6
    batches = [group for v in rows.values() for group in v["вызовы_по_шагам"] if group]
    assert sum(map(len, batches)) == 19 and len(batches) == 10 and sum(len(b)>1 for b in batches) == 5
    assert not any("verify_answer" in b for b in batches)
    assert sum(v["обращений_к_модели"] for v in rows.values()) == 17
    assert sum(v["итог_проверки"] == "принят" for v in rows.values()) == 5
    for item in rows.values():
        assert sum(item["токенов_запроса_по_обращениям"]) == item["токенов_запроса"]
        assert not any(item["текст_рассуждения_в_шагах_с_вызовами"])
    onegin = rows["onegin_ответ"]
    assert [len(g) for g in onegin["вызовы_по_шагам"]] == [2, 5, 0]
    assert onegin["токенов_запроса_по_обращениям"] == [1073, 1441, 2209]
    assert onegin["токенов_запроса"] == 4723
    full = read("ollama_editor_готовность")
    assert full["расход"]["токенов запроса по вызовам"] == [2193, 2893]
    verdict, keys = baseline(full)
    assert verdict == "отклонён" and keys == full["проверка"]["ссылки"]
    calls, answer = parse(full["messages"])
    assert full["проверка"]["нет в протоколе"] == ["T09"]
    assert "T09" not in str([c.result for c in calls]) and "T09" in answer
    assert answer.count("P5") == 2 and "P6" not in answer
    assert set(calls[0].result["готовы"]) - set(calls[1].result["статьи_с_нарушениями"]) == {"P1", "P2", "P7"}
    print("Сводка. 7 запусков, 17 обращений, 10 групп, 19 вызовов, 0 проверок по запросу модели.")


def witness():
    original = read("agent_l8_numbers")
    cases = original["сценарии"]
    assert original["инструментов"] == 7 and len(cases) == 5
    assert [r["обращений_к_модели"] for r in cases.values()] == [4, 3, 3, 2, 2]
    assert [r["вызовов"] for r in cases.values()] == [3, 1, 2, 1, 2]
    errors = read("tool_errors")
    assert len(errors) == 9 and sum("ошибка" in t["результат"] for t in errors) == 8
    assert errors[-1]["результат"]["узлы"] == ["Петербург"] and not errors[-1]["результат"]["строфы"]
    raw, _, runs = dataset("qa")
    parts = channels(runs, "a04")
    assert [ids(xs).index("6.XXVII")+1 for xs in parts.values()] == [1, 1, 66]
    assert ids(merge(parts, "z"))[:2] == ["6.XXVII", "6.XXVI"]
    assert "monsieur Guillot" in raw["6.XXVII"] and "Зарецкий" in raw["6.XXVI"]
    _, qs, r = dataset("onegin")
    assert position(ids(r["BGE-M3"]["o16"]), qs["o16"][1]) == 6
    known = answers_in(edges(), "секундант", "Онегин")
    assert known == {"Гильо"} and decide("Зарецкий", known) == UNKNOWN
    seconds = [t["утверждения"][0] for t in cases["секундант"]["попытки"]]
    assert [decide(a["A"], known, single=True, distinct=True) for a in seconds] == [NO, YES]
    issues = cases["готовность"]["попытки"][0]["утверждения"]
    claim, = [r for r in issues if r["статья"] == "P5"]
    line, = [r for r in journal()["P5"] if r["рецензент"] == "Rv3"]
    limit = date.fromisoformat(line["назначено"]) + timedelta(days=21)
    assert claim["свидетели"]["R66"] == [["P5", "рец_P5_Rv3", line["сдано"], str(limit)]]
    assert (date.fromisoformat(line["сдано"])-limit).days == 6
    for name, case in cases.items():
        print(name, "→".join(att["итог"] for att in case["попытки"]))


def safety():
    a = exercise("deps")
    b = exercise("credit")
    c = exercise("fee")
    assert [a.status, b.status, c.status] == ["принят", "принят", "отказ"]
    assert [a.steps, b.steps, c.steps] == [2, 3, 2]
    assert "2026-09-29" in b.attempts[0]["note"]
    assert exercise("credit", max_fixes=0).status == "отклонён"
    assert exercise("deps", max_steps=1).status == "исчерпан предел шагов"
    assert exercise("fee", llm=scripted(NO_DATA, NO_DATA, NO_DATA)).status == "отклонён"
    valid = b.messages[-1]["content"]
    for answer in [valid+"\nВика получила зачёт", valid.replace("Аня, ", ""), valid.replace("Боря", "Аня"),
                   valid.replace("R34", "R32"), valid+" [R35]", "", "В данных ответа нет"]:
        assert checker("credit")(answer, b.observations)[0] == "отклонён"
    assert checker("credit")(valid, b.observations[1:])[0] == "отклонён"
    tampered = deepcopy(b.observations)
    tampered[1]["result"]["проверки"]["Вика"]["нарушены"] = []
    assert checker("credit")(valid, tampered)[0] == "отклонён"
    changed = register()
    for row in changed:
        if row["студент"] == "Вика" and row["задание"] == "зад2":
            row["сдано"] = row["срок"]
    assert checker("credit", changed)(valid, b.observations)[0] == "отклонён"
    assert len(exercise("credit", entries=changed).attempts) == 1

    cases = {
        "read_rule": [{}, {"code": ""}, {"code": "R99"}, {"code": 34}],
        "search": [{}, {"query": " "}, {"id": "zzz"}, {"query": []}],
        "journal": [{}, {"who": ""}, {"who": "Другой"}, {"who": None}],
        "graph": [{}, {"source": "", "op": "ASK"}, {"op": "ASK", "source": "R34"},
                  {"op": "SELECT", "source": "R99"}, {"op": "DELETE", "source": "R34"}],
        "unknown": [{}],
    }
    next_call = batch(("search", {"query": CASES["fee"]}), prefix="other")
    calls = [batch((name, d)) for name, args in cases.items() for d in args]
    for s in ('', '{', '[]', '{"code":"R34","code":"R32"}', '{"code":"R34","new":0}'):
        broken = batch(("read_rule", {}))
        broken["tool_calls"][0]["function"]["arguments"] = s
        calls.append(broken)
    for bad in calls:
        trace = exercise("fee", llm=scripted(bad, next_call, NO_DATA))
        assert trace.status == "отказ" and trace.steps == 3
        assert "ошибка" in trace.observations[0]["result"]
    dup = deepcopy(next_call)
    dup["tool_calls"] *= 2
    assert exercise("fee", llm=scripted(dup)).status == "неверный номер вызова"
    assert exercise("fee", llm=scripted(next_call, next_call)).status == "неверный номер вызова"
    assert exercise("deps", max_batch=1).status == "неверная группа вызовов"
    print(len(calls), "ошибочных вызовов, за каждым успешный повтор и обоснованный отказ.")


def run():
    info, probs = repeat()
    assert info["parameters"] == 494032768 and info["tokenizer"] == 151665 and info["outputs"] == 151936
    assert info["vocab"] == 151643 and info["ids"][" wand"] == [28710] and info["ids"]["wand"] == [79810]
    assert (info["heads"], info["kv_heads"], info["layers"], info["positions"]) == (14, 2, 24, 32768)
    assert [round(x, 4) for x in probs] == [.9992, .8307, .2387]
    assert probability([9999, 9999], 0, .001) == .5
    states()
    recorded()
    witness()
    assert trial("onegin") == (.843, .86, .791, .857)
    assert trial("qa") == (.521, .610, .396, .575)
    assert trial("reg") == (.911, .925, .911, .924)
    safety()
    result = study()
    for r in result["cases"].values():
        assert len(r["log"]) == 3 and not r["result"]["observations"]
        assert r["result"]["status"] == "отклонён"
    text = result["cases"]["fee"]["log"][1]["message"]["content"]
    assert json.loads(text)["name"] == "search"

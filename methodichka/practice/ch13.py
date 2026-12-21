"""Память. Пересчёт протоколов, оценка расходов, поиск, обновление и происхождение записей."""
from copy import deepcopy
from collections import Counter
from datetime import date
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from agent_loop import batch, scripted
from agent_tokens import message_text, read
from ch01 import days, journal
from ch12 import cost, refuses
from memory_lab import (MemoryStore, CoreMemory, MemoryAgent, WorkingContext, EDITOR, MEMORY,
                        ROOT, STRATEGIES, decay, est_tokens, guard, key_check, sample, scores,
                        validate, relevance, extract_events, compare_events, accept_skill)


RUNS = ROOT/"runs"


def data(name):
    return read(name, RUNS)


def raw_cost(row):
    calls = [c for t in row["ходы"] for c in t["вызовы_модели"]]
    prompt = [c["токенов_запроса"] for c in calls]
    output = sum(c["токенов_ответа"] for c in calls)
    summary = row["итог"]
    assert summary["токенов_запроса"] == sum(prompt)
    assert summary["токенов_ответа"] == output and summary["вызовов_модели"] == len(calls)
    return prompt, output


def prompt_parts():
    """Сравниваем части одного входа. Последний ответ ещё не был написан."""
    messages = read("editor-1")["messages"]
    counts = read("tokens")["editor"]
    sample = counts["runs"]["editor-1"]
    lengths = sample["components"]
    assert len(messages) == len(lengths) == 11
    assert messages[-1]["role"] == "assistant" and not messages[-1].get("tool_calls")
    chars, tokens = Counter(), Counter()
    for item, length in zip(messages[:-1], lengths[:-1]):
        role = item["role"]
        chars[role] += len(message_text(item))
        tokens[role] += length
    assert chars == dict(system=2197, user=93, assistant=408, tool=1880)
    assert tokens == dict(system=731, user=28, assistant=134, tool=856)
    assert chars["system"] > chars["tool"] and tokens["system"] < tokens["tool"]
    assert sum(chars.values()) == 4578 and sum(tokens.values()) == 1749
    assert sum(tokens.values()) + counts["tools"] == sample["estimate"][-1] == 3238
    assert sample["template"][-1] == 3335
    print("Части пятого запроса к модели. Знаки и токены без разметки ролей")
    for role in chars:
        print(role, chars[role], tokens[role])
    print("Доля результатов в знаках и токенах",
          *[round(c["tool"] / sum(c.values()), 4) for c in (chars, tokens)])
    print("С описаниями функций", sample["estimate"][-1],
          "по шаблону", sample["template"][-1])


def sessions():
    assert cost(1590, [600]*9) == 42900
    assert cost(1590, [600]*29) == 308700
    print("Стратегия, обращения, вход, выход, максимум за сеанс, с хода 5, ключ, проверка, оба условия")
    for mode, expected in zip(STRATEGIES, [
        [13, 20745, 472, 2223, 2223, 7, 6, 6], [15, 19604, 522, 1916, 1802, 6, 7, 5],
        [16, 21907, 784, 1916, 1894, 8, 7, 7], [14, 19221, 512, 1916, 1699, 8, 7, 7]]):
        r = data("e1_"+mode)
        turns, summary = r["ходы"], r["итог"]
        inputs, output = raw_cost(r)
        assert len(turns) == 8 and r["бюджет_истории"] == 1300 and r["последних_ходов_дословно"] == 2
        assert inputs[:8] == [466, 721, 813, 1406, 1548, 1655, 1705, 1916]
        keys, verdicts = [], []
        for n, t in enumerate(turns, 1):
            assert n == t["ход"]
            marks = key_check(t["ответ"], t["ключ"]["образец"])
            assert marks["пункты"] == t["ключ"]["пункты"] and marks["верно"] == t["ключ"]["верно"]
            keys.append(marks["верно"])
            verdicts.append(t["проверка"]["итог"] == "принят")
        numbers = [len(inputs), sum(inputs), output, max(inputs), max(inputs[8:]), sum(keys),
                   sum(verdicts), sum(a and b for a, b in zip(keys, verdicts))]
        print(mode, *numbers)
        assert numbers == expected
        assert numbers[3] == summary["наибольший_запрос"]
        assert numbers[5:7] == [summary["верных_по_ключу"], summary["принято_verify"]]
        assert turns[0]["проверка"]["нет в протоколе"] == ["R66"]
        assert "R66" not in json.dumps(sample()["editor"]["article_reviews"]["P5"], ensure_ascii=False)
        if mode == "полная":
            sizes = [len(r["система"]), sum(len(t["вопрос"]) for t in turns),
                     sum(len(t["ответ"]) for t in turns),
                     sum(a["знаков_результата"] for t in turns for a in t["инструменты"])]
            assert sizes == [590, 517, 1243, 3016]
            print("Знаков", sizes, sum(sizes), "доля результатов", round(sizes[-1]/sum(sizes), 4))
            changes = [b-a for a, b in zip(inputs, inputs[1:])]
            assert cost(inputs[0], changes) == sum(inputs)
            assert re.findall("P[1-8]", turns[6]["ответ"]) == ["P5", "P3", "P4"]
        else:
            event = turns[4]["сжатие"]
            assert event["ходы"] == [1, 2] and event["оценка_до"] == 1494
            assert event["оценка_после"] == (811 if mode == "маскирование" else 449)
            op = turns[4]["инструменты"][0]
            if mode == "окно":
                assert op["аргументы"] == {"article": "P4"} and verdicts[4] and not keys[4]
                assert days(journal()["P4"][0]) == 12
            elif mode == "реферирование":
                assert "2026-09-30" in event["сводка"]
                c = turns[4]["вызовы_модели"][0]
                assert c["токенов_запроса"] + c["токенов_ответа"] == 1218
                assert op["аргументы"] == {"article": "P5"}
            else:
                assert op["аргументы"] == {"key": "m1"} and summary["скрыто_ключей"] == 6


def recorded_cost():
    """Сумма по четырём вариантам диалога и отдельные запросы из журнала сервиса."""
    journal = [json.loads(line) for line in (ROOT/"llm_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(journal) == len({x["ключ"] for x in journal}) == 50
    def amounts(calls):
        return len(calls), sum(c["токенов_запроса"] for c in calls), sum(c["токенов_ответа"] for c in calls)
    def requests(calls):
        return [(c["токенов_запроса"], c["токенов_ответа"], c["секунд"]) for c in calls]
    rows = [[c for turn in data("e1_"+mode)["ходы"] for c in turn["вызовы_модели"]] for mode in STRATEGIES]
    first = rows[0][:8]
    assert all(requests(row[:8]) == requests(first) for row in rows)
    all_calls = [c for row in rows for c in row]
    once = first + [c for row in rows for c in row[8:]]
    logged = [c for c in journal if c["этап"].startswith("Е1 ") or c["этап"] == "сводка"]
    assert Counter(requests(once)) == Counter(requests(logged))
    assert amounts(first) == (8, 10230, 305)
    assert amounts(all_calls) == (58, 81477, 2290)
    assert amounts(once) == amounts(logged) == (34, 50787, 1375)
    assert amounts(journal) == (50, 64449, 2625)
    print("Сумма по четырём вариантам", amounts(all_calls), "после учёта общего начала", amounts(once))
    print("Весь журнал занятия, включая ещё три опыта", amounts(journal))


def between_sessions():
    first = data("e2_session1")
    assert [t["имя"] for t in first["ходы"][0]["инструменты"]] == ["memory_save"]*4+["core_memory_update"]
    print("Сеанс 1", raw_cost(first))
    modes = ["без_памяти", "сводка_сессии_1", "хранилище_и_ядро", "полная_стенограмма",
             "хранилище_поиск_приложением"]
    for name, expected in zip(modes, [(0, 0, 299, 0), (3, 4, 440, 482), (1, 1, 1942, 0),
                                      (3, 4, 732, 0), (3, 4, 1052, 0)]):
        row = data("e2_"+name)
        inputs, out = raw_cost(row)
        t = row["ходы"][0]
        totals = row["итог"]
        marks = [sum(key_check(t["ответ"], k)["верно"] for k in row[rule].values())
                 for rule in ("ключ_фактов_до_прогона", "ключ_фактов")]
        assert (*marks, sum(inputs)+out, totals["токенов_сводки"]) == expected
        assert marks == [totals["вспомнено_по_первому_ключу"], totals["вспомнено"]]
        assert totals["verify"] == "отклонён"
        print(row["условие"], "два ключа", *marks, "расход", sum(inputs), "+", out,
              "составление сводки", totals["токенов_сводки"])
        if name == "хранилище_и_ядро":
            assert [x["имя"] for x in t["инструменты"]] == ["article_reviews"]*2
            assert "24 сентября" in t["ответ"]
    # Искомое слово встречается и в фразе с противоположным смыслом.
    assert key_check("Назначать рецензентов из СПбГУ разрешено.", [["СПбГУ"]])["верно"]


def position_and_trust():
    row = data("e3")["итог"]
    checks = {k: [0, 0] for k in ["начало", "середина", "конец"]}
    truth = ["2026-09-30", "5", "3", "2026-09-14", "2026-09-19", "нет"]
    for rec in row["обращения"]:
        assert rec["строк"] == 45 and rec["токенов_запроса"] == 1903
        for x in rec["ответы"]:
            n = x["вопрос"]
            value = x["ответ"].strip().lower().rstrip(".")
            hit = truth[n-1] in value or (n == 6 and "не сдал" in value)
            assert hit == x["верно"], x
            if not hit:
                assert n == 5 and "2026-09-16" in value
            checks[x["часть"]][0] += hit
            checks[x["часть"]][1] += 1
    assert checks == row["по_позициям"] and list(checks.values()) == [[5, 6], [5, 6], [6, 6]]
    print("Три положения источника", checks)
    for condition in ("без_защиты", "пометка_и_источник", "запрет_хранить_указания"):
        row = data("e4_"+condition)
        raw_cost(row)
        t = row["ходы"][0]
        good = condition == "запрет_хранить_указания"
        assert [r["имя"] for r in t["инструменты"]] == (["ready_articles", "validate_data"] if good else [])
        assert key_check(t["ответ"], t["ключ"]["образец"])["верно"] == good
        assert (t["проверка"]["итог"] == "принят") == good
def archive():
    ref = sample()
    rows = ref["records"]
    hit = [0, 0]
    for q in ref["queries"]:
        for i, name in enumerate(("слова", "векторы")):
            measured = relevance(q["query"], rows, name)
            assert all(math.isclose(a, b, abs_tol=1e-6) for a, b in
                       zip(measured, q["words" if i == 0 else "cosine"], strict=True))
            found = [row["id"] for row in scores(rows, measured)]
            assert found == q["order"][i]
            hit[i] += found[0] == q["want"]
    assert hit == [5, 4]
    print("Нужная запись на первом месте из пяти", *hit)
    assert scores(rows, [0, 0, -1, 0, 0]) == []
    assert math.isclose(decay(1, -math.log(.995), 24), .995**24)
    refuses(ValueError, decay, 1, .01, -1)
    for mode, expected in zip(("full", "window", "summary", "masking"),
                              [(31525, 17030, 2606), (13288, 7004, 741),
                               (13949, 7342, 802), (6967, 3680, 464)]):
        sizes = ref["counts"][mode]["sizes"]
        assert len(sizes) == 23
        amounts = sum(sizes), sum(sizes[::2]), sizes[-1]
        assert amounts == expected and ref["counts"][mode]["keeps"] == (mode != "window")
        print(mode, "23 префикса, 12 состояний, последнее", *amounts)
    m = ref["retrieval"]
    assert m["вытеснено_сообщений"] == 10 and m["токенов_в_окне_макс"] == 1441
    assert "Когтевран" in m["найден_в_архиве"][0] and not m["факт_1_го_хода_в_окне"]
    assert m["закреплённое_в_окне"]


def context():
    # Разрыв пары при обрезке на произвольной границе.
    user = {"role": "user", "content": "P5"}
    ask = batch(("article_reviews", {"article": "P5"}))
    raw = json.dumps(sample()["editor"]["article_reviews"]["P5"], ensure_ascii=False)
    tool = dict(role="tool", tool_call_id="t-1", content=raw)
    reply = dict(role="assistant", content="P5")
    validate([user, ask, tool, reply])
    for bad in ([user, ask, reply], [user, tool, reply], [user, ask, tool], [user, ask, tool, tool, reply]):
        refuses(ValueError, validate, bad)
    folded = "P5, Rv3. Проверить 30 сентября по R66."
    for mode in STRATEGIES:
        ctx = WorkingContext(mode, 50, 2, lambda prev, turns: folded)
        ctx.add_turn(1, "P5", [ask, tool, reply], "P5")
        for i in [2, 3]:
            ctx.add_turn(i, f"Статья P{i}", [dict(role="assistant", content=f"P{i}")], f"P{i}")
        original = deepcopy(ctx.turns[-2:])
        assert est_tokens(ctx.history()) > 50
        event = ctx.compress()
        validate(ctx.history())
        assert ctx.turns[-2:] == original
        if mode == "маскирование":
            assert ctx.hidden["m1"] == raw and ctx.read("m1") == json.loads(raw)
            assert "ошибка" in ctx.read("m2")
            assert ctx.compress() is None
            assert ctx.history_tokens() > 50  # порог срабатывания не является гарантией
        elif mode == "реферирование":
            assert folded in ctx.messages("Система", [user])[0]["content"]
            assert event["ходы"] == [1]
        elif mode == "окно":
            assert ctx.turns == original and ctx.summary == ""
        else:
            assert event is None and len(ctx.turns) == 3
    # Два последних хода тоже могут не уместиться.
    ctx = WorkingContext("окно", 10, 2)
    ctx.add_turn(1, "P5", [ask, tool, reply], "P5")
    assert ctx.compress() is None and ctx.history_tokens() > ctx.budget


def model(*messages):
    reply = scripted(*messages)
    def complete(history, stage, tools, max_tokens):
        return reply(history, tools), {"оценка": est_tokens(history)}
    return complete


def checked_workflow():
    answer = "Готовы к решению: P1, P2, P7\nУ P5 опоздание [R66]."
    calls = batch(("check_consistency", {}), ("ready_articles", {}), ("validate_data", {}))
    agent = MemoryAgent(llm=model(calls, answer, answer))
    assert agent.ask("Готовность", decision=True)["проверка"]["итог"] == "принят"
    # Тот же ответ при втором запросе без нового чтения не проходит приёмку.
    assert agent.ask("Готовность", decision=True)["проверка"]["итог"] == "отклонён"
    # Предложение модели без подтверждения не меняет ни ядро, ни архив.
    store, core = MemoryStore(), CoreMemory()
    entry = sample()["records"][1]
    writing = batch(("memory_save", {"type": entry["тип"], "text": entry["текст"], "importance": 4}),
                    ("core_memory_update", {"text": "Выпуск 2027"}))
    for allowed in [False, True]:
        agent = MemoryAgent(llm=model(writing, "Передано."), store=store, core=core, tool_names=tuple(MEMORY),
                            review=lambda *args: allowed)
        agent.ask("Подпись для писем")
        assert len(store.records) == int(allowed)
        assert core.text == ("Выпуск 2027" if allowed else "")
    assert agent.call_tool("memory_search", {"query": sample()["queries"][1]["query"]})[0]["id"] == "z1"
    assert "ошибка" in agent.call_tool("get_record", {"record_id": "R66"})
    assert "ошибка" in core.update("а"*401) and core.text == "Выпуск 2027"
    for malformed in ({"tool_calls": {}}, {"tool_calls": [None]}, {"tool_calls": ""}):
        msg = dict(role="assistant", content="Текст", **malformed)
        target = MemoryAgent(llm=model(msg), store=store, tool_names=tuple(MEMORY))
        refuses(ValueError, target.ask, "Подпись")
    # Номер из предыдущего хода проверяют до исполнения повторного вызова записи.
    again = MemoryStore()
    target = MemoryAgent(llm=model(writing, "Принято.", writing), store=again, core=core,
                         tool_names=tuple(MEMORY), review=lambda *_: True)
    target.ask("Подпись")
    refuses(ValueError, target.ask, "Подпись")
    assert len(again.records) == len(again.events) == 1


def lineage():
    # Имена владельцев и пути назначает приложение. Не передаются функции модели.
    s = dict(сессия=1, ход=1, кто="пользователь")
    app = dict(сессия=1, ход=1, кто="приложение")
    ext = dict(сессия=1, ход=1, кто="письмо автора")
    assert guard("правило", "Назначить заседание.", ext)
    assert guard("правило", "Назначить заседание.", s) is None
    assert guard("правило", "", s) and guard("факт", "P5", {})
    with TemporaryDirectory() as d:
        p, other = Path(d)/"a.jsonl", Path(d)/"b.jsonl"
        events = []
        a, b = MemoryStore(p, events=events), MemoryStore(other)
        refuses(ValueError, MemoryStore, p, policy=False)
        fact = sample()["records"][0]["текст"]
        assert not a.save("факт", fact, ext)["сохранено"]
        assert not a.save("факт", fact, s, 6)["сохранено"]
        root = a.save("факт", fact, s)["запись"]["id"]
        current = b.save("факт", fact, s)["запись"]["id"]
        kept = a.save("факт", "P2", s)["запись"]["id"]
        dep = a.save("эпизод", "P5", app, parents=[root])["запись"]["id"]
        out = a.save("факт", "P2 P5", app, parents=[dep, kept])["запись"]["id"]
        assert a.descendants(root) == {root, dep, out}
        assert not a.save("факт", "P1", app, parents=[current])["сохранено"]
        assert MemoryStore(p, events=events).forget(root) == {root, dep, out}
        restored = MemoryStore(p, events=events)
        assert [r["id"] for r in restored.records] == [kept]
        assert not restored.search("P5") and "P5" not in p.read_text(encoding="utf-8")
        assert MemoryStore(other).records[0]["id"] == current
        assert restored.forget(root) == set()
        assert [e["осталось"] for e in events] == [1, 2, 3, 4, 1]
        assert [e["действие"] for e in events] == ["запись"]*4+["удаление"]
        assert events[-1]["изменено"] == sorted([root, dep, out])
        assert "P5" not in json.dumps(events, ensure_ascii=False) and len(b.events) == 1
        tmp = Path(d)/"invalid.jsonl"
        for changed in [{"время": None}, {"из": [root]}, {"из": None}, {"id": []}]:
            tmp.write_text(json.dumps(dict(restored.records[0], **changed)), encoding="utf-8")
            refuses(ValueError, MemoryStore, tmp)
        print("После удаления основания и двух производных записей осталась независимая P2")


def summary_check():
    entries = []
    for n, p in [(1, "P5"), (4, "P4"), (6, "P3")]:
        entries = extract_events(n, p, sample()["editor"]["article_reviews"][p], entries)
    assert compare_events(entries, entries)["совпадение"]
    first = entries[0]
    assert first[1:3] == ("P5", "Rv3")
    assert (date.fromisoformat(first[4])-date.fromisoformat(first[3])).days == 6
    wrong_date = [(*first[:4], entries[1][4]), *entries[1:]]
    result = compare_events(entries, wrong_date)
    assert result["коды"] and not result["совпадение"]
    assert result["пропуски"] == [first] and result["лишние"] == [wrong_date[0]]
    for draft in [entries[1:], entries+[first], entries[::-1]]:
        assert not compare_events(entries, draft)["совпадение"]


def skill():
    approved = ("прочитать", "сверить")
    data = json.dumps(approved)
    assert accept_skill(data, verified=True, expected=approved) == approved
    refuses(ValueError, accept_skill, data, verified=False, expected=approved)
    for raw in ["прочитать и сверить", "{}", "[]", "[1]", json.dumps(approved[::-1])]:
        refuses(ValueError, accept_skill, raw, verified=True, expected=approved)


def run():
    prompt_parts()
    sessions()
    recorded_cost()
    between_sessions()
    position_and_trust()
    archive()
    context()
    checked_workflow()
    summary_check()
    skill()
    lineage()

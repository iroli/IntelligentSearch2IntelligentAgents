"""Агент занятия 9. Три разных вопроса о ссылке, решении и содержании ответа."""
from copy import deepcopy
import json
import re

from agent_checks import ACCEPT, REJECT, REFUSE, cited, original_cited, parse, references_pass, verify
from agent_eval import baseline, coverage, metrics
from agent_tokens import REPHRASED, read
from ch01 import journal, links
from ch03 import classify
from retrieval import Index, analyse, load


def checks():
    issued = {"R61", "R65"}
    assert references_pass({"R65"}, issued)
    assert not references_pass({"R65", "R66"}, issued)
    assert not references_pass(set(), issued)
    assert cited("метки [Р5] [Р66, С06, Т10]", "editor") == {"P5", "R66", "S06", "T10"}
    for t in ["[R65, R99]", "[неизвестно]", "[]", "[R65", "R65]", "[[R65]]", "[R65, ]", "[R65a]"]:
        try:
            cited(t, "editor")
        except ValueError:
            pass
        else:
            raise AssertionError(t)

    base = read("editor-1")
    msg = base["messages"]

    def judge(text, source=msg):
        return verify(source[:-1]+[{"role": "assistant", "content": text}], require_decision=True)

    first = "Готовы к решению: P1, P2, P7"
    reason = "\nРецензия на P5 сдана позже срока [P5] [R66]."
    assert judge(first+reason)["итог"] == ACCEPT
    assert judge(first+", P5"+reason)["замечания"] == ["Лишние P5"]
    assert judge(first.replace(", P7", "")+reason)["замечания"] == ["Пропущены P7"]
    assert judge(first+", P10"+reason)["итог"] == REJECT
    assert judge(first+", P2"+reason)["итог"] == REJECT
    assert judge(first+reason+"\n"+first+", P5")["итог"] == REJECT

    # TDD. Указана верная ссылка, но нет решения на вопрос о готовности.
    changed = deepcopy(base)
    changed["messages"][-1]["content"] = reason
    assert baseline(changed)[0] == ACCEPT
    assert judge(reason)["итог"] == REJECT
    assert judge(first+reason, msg[:4]+msg[6:])["итог"] == REJECT
    assert judge(first+reason, msg[:6]+msg[8:])["итог"] == REJECT
    assert judge(first+reason, msg[:2]+msg[4:])["итог"] == REJECT
    assert judge("В данных ответа нет.")["итог"] == REFUSE
    assert judge(first+reason+"\nВ данных ответа нет.")["итог"] == REJECT

    # То же поле, но нет успешного вызова. Ни пояснение ошибки, ни самопроверка не дают сведений.
    example = read("editor-2")["messages"]
    text = {"role": "assistant", "content": "Три недели [R66]."}
    short = example[:2]+example[-3:-1]+[text]
    assert verify(short, require_text=True)["итог"] == ACCEPT
    assert verify(example[:2]+example[4:6]+[text])["итог"] == ACCEPT
    assert verify(example[:2]+example[4:6]+[text], require_text=True)["итог"] == REJECT
    for name, obj in [("verify_answer", {"запись": "R66", "формулировка": "R66"}),
                      ("get_record", {"ошибка": "Нужен код вида R66"})]:
        tmp = deepcopy(short)
        tmp[2]["tool_calls"][0]["function"]["name"] = name
        tmp[3]["content"] = json.dumps(obj, ensure_ascii=False)
        assert verify(tmp)["итог"] == REJECT
    assert verify(short[:-2]+[text])["итог"] == REJECT
    assert verify(short+short[2:])["итог"] == REJECT
    assert verify(short[:-1]+short[2:])["итог"] == REJECT
    assert verify(short[:-1])["итог"] == REJECT
    wrong = deepcopy(short)
    wrong[2]["tool_calls"][0]["function"]["arguments"] = '{"record_id": "R65"}'
    assert verify(wrong)["итог"] == REJECT
    wrong[2]["tool_calls"][0]["function"]["arguments"] = '{"record_id": "Р 66"}'
    assert verify(wrong, require_text=True)["итог"] == ACCEPT
    # В функции norm_id из занятия удаляют обычный пробел внутри номера.
    wrong[2]["tool_calls"][0]["function"]["arguments"] = '{"record_id": "Р\u00a066"}'
    assert verify(wrong, require_text=True)["итог"] == REJECT
    for malformed in ["{", "[]", '{"k": 2, "k": 3}', '{"record_id": "R66", "k": NaN}']:
        tmp = deepcopy(short)
        tmp[2]["tool_calls"][0]["function"]["arguments"] = malformed
        assert verify(tmp)["итог"] == REJECT

    # Два вызова за одно обращение к модели. Можно сопоставить и обратный порядок результатов.
    batch = deepcopy(msg)
    batch[2]["tool_calls"] += batch[4]["tool_calls"]
    batch = batch[:3]+[batch[5], batch[3]]+batch[6:]
    assert judge(first+reason, batch)["итог"] == ACCEPT
    batch[3]["tool_call_id"] = "чужой вызов"
    assert judge(first+reason, batch)["итог"] == REJECT
    print("Проверены обязательная строка решения, ошибки данных, источники и номера вызовов.")


def stubs():
    info, tokens = read("p2_numbers"), read("tokens")
    for domain in ("editor", "onegin"):
        rows = info[domain]
        count = tokens[domain]
        tools = read(domain+"-tools")
        assert len(tools) == rows["инструментов"]
        if domain == "editor":
            descriptions = {item["function"]["name"]: item["function"]["description"] for item in tools}
            assert "0,92" in descriptions["search_vectors"] and "0,75" in descriptions["search_words"]
            assert "средний обратный ранг 1,0" in descriptions["search_vectors"]
            assert "средний обратный ранг" not in descriptions["search_words"]
        assert len(json.dumps(tools, ensure_ascii=False)) == rows["символов описаний"]
        assert count["tools"] == rows["токенов описаний"]
        assert count["system"] == rows["токенов AGENTS.md"]
        for j, (name, case) in enumerate(rows["сценарии"].items(), 1):
            run = f"{domain}-{j}"
            r = read(run)
            m = r["messages"]
            assert name == r["сценарий"] and m[1]["content"] == case["вопрос"]
            events, answer = parse(m)
            assert len(events) == case["вызовов инструментов"] and all(e.success for e in events)
            assert baseline(r) == (case["итог"], case["ссылки"])
            assert len(m[0]["content"]) == rows["символов AGENTS.md"]
            record = count["runs"][run]
            assert len(record["components"]) == len(m)
            totals = [count["tools"]+sum(record["components"][:i]) for i in range(2, len(m), 2)]
            assert totals == case["токенов запроса по шагам"] == record["estimate"]
            score = [coverage(s, m, domain) for s in re.split(r"(?<=[.!?])\s+|\n+", answer)
                     if original_cited(s, domain)]
            if r["проверка"]["итог"] != REFUSE:
                a = r["проверка"]["атрибуция"]
                assert (a["обоснованы источником"], a["предложений со ссылкой"]) == (
                    sum(x >= .6*y for x, y in score if y), sum(y > 0 for x, y in score))
            verified = verify(m, domain, name == "готовность", scripted=True)
            # В расширенной проверке отказ должен быть отдельной фразой без дополнительных заявлений.
            assert verified["итог"] == (REJECT if name == "нет ответа" else case["итог"])
            print(domain, name, case["итог"], "словесная опора", score)
    full = read("editor-1")["messages"]
    assert coverage("P5 не готова: рецензия сдана позже срока [P5] [R66].", full, "editor") == (7, 7)
    assert coverage("P5 не готова: рецензия сдана позже срока [R66].", full, "editor") == (6, 7)
    # Облачный опыт. В сводке есть текст ответа, но только длина результатов инструментов.
    trials = read("protocols_numbers")["прогоны"]
    summary = trials["editor_готовность"]
    first = full[:8]
    calls = [c["function"] for m in first for c in m.get("tool_calls", [])]
    assert [c["name"] for c in calls] == summary["вызовы_по_шагам"][0]
    assert all(not json.loads(c["arguments"]) for c in calls)
    assert sum(len(m["content"]) for m in first if m["role"] == "tool") == (
        summary["символов_в_результатах_инструментов"]) == 1533
    fragments = re.split(r"(?<=[.!?])\s+|\n+", summary["ответ"])
    score = [coverage(x, first, "editor") for x in fragments if original_cited(x, "editor")]
    assert score == [(5, 6), (3, 5), (4, 5), (9, 18), (4, 4), (6, 6), (5, 5)]
    print("Сводка, восстановленные результаты", score)
    assert len(trials["onegin_ответ"]["вызовы_по_шагам"][1]) == 5
    assert trials["editor_нет_ответа"]["вызовы_по_шагам"] == [["search_vectors"], ["get_record"], []]
    r, v, w = classify(journal())
    assert r == json.loads(full[7]["content"])["готовы"]
    bad = set(json.loads(full[5]["content"])["статьи_с_нарушениями"])
    assert bad == {p for p, _, _ in v}
    assert set(r)-bad == {"P1", "P2", "P7"} and len(w) == 3
    assert sum(len(v) for v in links().values()) == 65
    assert len(set(links()["R65"])) == 4
    totals = tokens["editor"]["runs"]["editor-1"]
    assert sum(totals["estimate"]) == 13590 and sum(totals["template"]) == 14055


def questions():
    docs, _, weights = load()
    index = Index(docs, weights)
    evidence = set(analyse(" ".join(docs["R66"].values())))
    items = read("tokens")["search"]
    assert len(items) == 4
    for i, (row, question) in enumerate(zip(items, REPHRASED)):
        assert row["query"] == question and row["first"] == "R66"
        order = [k for k, _ in index.search(question, k=31)]
        assert row["words"] == order
        assert row["shared"] == sorted(set(analyse(question)) & evidence)
        position = order.index("R66")+1 if "R66" in order else None
        assert position == (None, 9, 1, 1)[i]
        assert row["cosine"] == (.644, .733, .732, .624)[i]
        print(question, position, row["cosine"])


def run():
    from goose_probe import check
    goose = read("goose")
    check(goose)
    assert goose["version"] == "1.50.0" and goose["instruction"] == 3891
    checks()
    stubs()
    questions()
    for domain, counts, accuracy in [
            ("editor", (3, 0, 3, 0, 51, 11, 122369, 1513, 1), (.1375, .1)),
            ("onegin", (13, 3, 3, 6, 40, 8, 64132, 1398, 0), (.1875, .15625))]:
        results, tools, averages = metrics(domain)
        assert tuple(results[k] for k in [ACCEPT, REFUSE, "попадания", "проверка адресов и формата",
            "вызовов модели", "напоминания", "токенов запроса", "токенов ответа", "нет финала"]) == counts
        assert averages == accuracy
        assert not results["ключ"] and not tools["sparql_query"]
    events, answer = parse(read("q11")["messages"])
    assert not answer and len(events) == 12
    assert all(not e.success for e in events[6:])
    assert [e.args for e in events[6:9]] == [e.args for e in events[9:]]
    assert sum(read("q11")["расход"]["токенов запроса по вызовам"]) == 35065
    assert verify(read("a11")["messages"], "onegin", require_text=True)["итог"] == REJECT
    assert verify(read("a11")["messages"], "onegin")["итог"] == ACCEPT
    assert verify(read("q05")["messages"])["итог"] == REJECT

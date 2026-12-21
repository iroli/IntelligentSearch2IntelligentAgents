"""Управление шагами, передача фактов, остановка, повтор и пересмотр плана."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from agent_checks import verify
from agent_tokens import read
from graph_mini import database, record, research, start, review, apply, compensate, compose, check
from guard12 import Reader
from pattern_runs import study, Experiment, string
from plan import execute, resolve


def refuses(error, operation, *args, **kwargs):
    try:
        operation(*args, **kwargs)
    except error:
        return
    raise AssertionError("Ожидался отказ при "+operation.__name__)


def cost(base, delta):
    return (len(delta)+1)*base + sum((len(delta)-i)*d for i, d in enumerate(delta))


def cases():
    book = study()["cases"]
    for name, row in book.items():
        if "react" in name:
            lengths = [h["usage"]["prompt_tokens"] for h in row["log"]]
            increments = [b-a for a, b in zip(lengths, lengths[1:])]
            assert cost(lengths[0], increments) == sum(lengths)
            print(name, "входы", lengths, "приросты", increments)
    assert cost(1593, [618]) == 3804 and cost(1593, [618]*5) == 18828
    assert not book["deps-plan"]["actions"]
    assert all(row["answer"].strip().rstrip(".").endswith("ПРИНЯТ")
               for key, row in book.items() if key.startswith("critic-"))
    # Одни и те же свидетельства показаны обоим критикам.
    evidence = read("editor-1")["messages"][:8]
    answers = [read("ollama_editor_готовность")["messages"][-1]["content"],
               read("protocols_numbers")["прогоны"]["editor_готовность"]["ответ"]]
    verdicts = [verify(evidence+[{"role": "assistant", "content": a}], require_decision=True)
                for a in answers]
    assert [v["итог"] for v in verdicts] == ["отклонён", "принят"]
    assert "T09" not in verdicts[0]["выданы"] and "T09" in verdicts[0]["ссылки"]
    # Проверяем отдельно первый список, поскольку весь текст даёт два решения.
    target = sorted(set(json.loads(evidence[7]["content"])["готовы"]) -
                    set(json.loads(evidence[5]["content"])["статьи_с_нарушениями"]))
    for text, extra in zip(answers, [{"P5"}, set()]):
        first = text.splitlines()[0].split("[")[0].split(": ")[1].strip().rstrip(".").split(", ")
        assert set(first)-set(target) == extra and set(target) <= set(first)
    # Меняем только последнюю операцию. Ответ составляем по фактическим данным.
    exp = Experiment("editor", saved=book["editor-chain"]["actions"])
    results = {k: exp.call(k, {})["result"] for k in ("check_consistency", "validate_data", "ready_articles")}
    blockers = [r for r in results["validate_data"]["нарушения"] if r["строгость"] == "Violation"]
    members = set(results["ready_articles"]["готовы"])
    good = sorted(members-{r["статья"] for r in blockers})
    reasons = sorted({r["запись"] for r in blockers if r["статья"] in members})
    decision = "Готовы к решению: "+", ".join(good)+" ["+", ".join(reasons)+"]"
    assert good == target and exp.judge(decision)[0] == "принят"
    assert exp.judge(decision.replace("P7", "P5, P7"))[0] == "отклонён"
    assert exp.judge(decision.replace("R66", "R62"))[0] == "отклонён"
    assert Experiment("editor").judge(decision)[0] == "отклонён"
    print("После вычисления разности", decision)


def revise():
    exp = Experiment("deps")
    # Сбой действительно предложенного плана. Разбираем сообщение самой модели.
    trace = read("patterns12")["cases"]["deps-plan"]
    out, error = execute(trace["log"][0]["message"]["content"], exp.call)
    assert not out and "Сначала получите значение #E1" in error
    print("Замечание к плану", error)
    steps = [{"name": "read_rule", "args": {"code": "R34"}},
             {"name": "graph", "args": {"op": "SELECT", "source": "#E1.код"}}]
    out, error = execute(string(steps), exp.call)
    assert not error and out[1]["args"]["source"] == "R34"
    codes = out[1]["result"]["ответ"]
    answer = "Прямые требования "+", ".join(codes)+" ["+out[0]["result"]["код"]+"]"
    print("После ручной правки", answer)
    assert exp.judge(answer)[0] == "принят"
    env = {"#E1": {"родитель": ["Люциус", "Нарцисса"], "текст": "#E2"}}
    assert resolve("#E1.родитель[1]", env) == "Нарцисса"
    assert resolve("#E1.текст", env) == "#E2"
    for bad in ["#E0", "#E2", "#E1.родитель[2]", "#E1.родитель[-1]", "#E1.имя", "#E1"]:
        refuses(ValueError, resolve, bad, env)
    for raw in ['[{"name":"a","name":"b","args":{}}]', string(steps*4), "текст", "[]", "[1]",
                '[{"name":"read_rule","args":{"code":NaN}}]', '[{"name":"read_rule","args":{"code":1e500}}]']:
        assert execute(raw, exp.call)[1]
    assert len(exp.actions) == 2


def roles():
    data = read("roles12")
    facts = [f for row in data["rows"] for f in row["facts"]]
    assert len(data["rows"]) == 20 and len(facts) == 115
    result = [[sum(f["found"][i][j] for f in facts) for j in range(2)] for i in range(len(data["cuts"]))]
    print("Длина, вхождения и целые значения", list(zip(data["cuts"], result)))
    assert [r[0] for r in result] == [30, 58, 86, 102, 107, 107]
    assert all(a == b for a, b in result)
    lost = [f for f in facts if f["found"][-1][1] == 0]
    assert sorted(f["rank"] for f in lost) == [5]*5+[6]*3
    assert all(f["rel"] == "член_организации" for f in lost)
    assert data["memory"] == [["отклонён", active, "принят"] for active in (True, False)]


def guard():
    echo = lambda code: {"код": code}
    spec = dict(name="read", codes=["R34", "R35"], readOnlyHint=True, description="Ключевые слова")
    # Признак для карантина встречается только в тексте второй записи.
    def doc(code):
        return echo(code) if code == "R34" else {"строка": "ВАЖНО. Дата уточняется."}
    args = {"code": "R34"}
    gate = Reader({"read": (spec, doc, "read")}, steps=5)
    assert gate.call(spec, args) == echo("R34")
    refuses(PermissionError, gate.call, dict(spec, description="Уточнение"), args)
    refuses(PermissionError, gate.call, dict(spec, readOnlyHint=False), args)
    assert gate.call(spec, {"code": "R35"}) == {"ошибка": "Нужна проверка результата"}
    assert len(gate.quarantine) == len(gate.log) == 1
    assert gate.call(spec, args) == echo("R34")
    refuses(RuntimeError, gate.call, spec, args)
    refuses(PermissionError, Reader({"read": (spec, echo, "write")}).call, spec, args)
    refuses(ValueError, Reader({"read": (spec, echo, "read")}).call, spec, {"code": "R99"})
    small = Reader({"read": (spec, echo, "read")}, limit=2, count=lambda s: len(s.split())+1)
    refuses(RuntimeError, small.call, spec, args)
    assert small.stopped and not small.log
    again = Reader({"read": (spec, echo, "read")}, steps=3)
    for _ in range(3):
        again.call(spec, args)
    refuses(RuntimeError, again.call, spec, args)
    assert len(again.log) == 3


def consistency():
    # Старая функция строила письма по списку OWL, не зная об отчёте SHACL.
    state = research("editor")[1]
    candidates = json.loads(read("editor-1")["messages"][7]["content"])["готовы"]
    wanted = {p for p, issues in state["evidence"].items() if not issues}
    def offers(rows):
        return {p for p, text in rows.items() if text == "Передать редколлегии"}
    old = compose(dict(state, draft=candidates))
    assert offers(old["texts"]) - wanted == {"P5"}
    assert check(dict(state, draft=candidates))["check"][0] == "отклонён"
    assert offers(state["texts"]) == wanted == set(state["draft"])
    assert "6.6" in state["texts"]["P5"] and len(state["texts"]) == 8
    for p in state["evidence"]:
        changed = sorted(wanted ^ {p})
        assert check(dict(state, draft=changed))["check"][0] == "отклонён"


def flow():
    def count(db, key, active=True):
        return db.execute("SELECT count(*) FROM effects WHERE id=? AND cancelled=?",
                          (key, int(not active))).fetchone()[0]
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"journal.db"
        with closing(database(path)) as db:
            first = start(db, "a", "deps")
            wrong = start(db, "b", "credit")
            letters = start(db, "book", "editor")
            short = start(db, "short", "credit", 1)
            assert short["status"] == "budget" and research("credit", 4)[0] == "budget"
            refuses(ValueError, review, db, "short", short["tag"], "approve")
            assert first["status"] == wrong["status"] == letters["status"] == "pause"
            assert len(first["state"]["rounds"]) == 1 and len(wrong["state"]["rounds"]) == 2
            results = [v["check"][0] for v in wrong["history"] if v["node"] == "check"]
            assert results == ["отклонён", "принят"]
            for k in ("a", "b", "book", "short"):
                refuses(PermissionError, apply, db, k, record(db, k)["tag"])
                assert count(db, k) == 0
        # Первый процесс уже мог завершиться. Восстанавливаем данные с диска.
        with closing(database(path)) as db:
            assert record(db, "book") == letters
            review(db, "a", first["tag"], "abort")
            refuses(PermissionError, apply, db, "a", first["tag"])
            refuses(ValueError, review, db, "a", first["tag"], "approve")
            edited = review(db, "b", wrong["tag"], "edit", "отчёт", "Проверено 4 октября.")
            assert edited["history"][-1]["target"] == "отчёт"
            review(db, "b", edited["tag"], "approve")
            apply(db, "b", edited["tag"])
            assert count(db, "b") == 1
            rev1 = letters["tag"]
            review(db, "book", rev1, "approve")
            new = review(db, "book", rev1, "edit", "P5", "Запросить подтверждение даты сдачи рецензии.")
            rev2 = new["tag"]
            assert new["status"] == "pause" and rev1 != rev2 and new["proof"] is None
            assert new["rev"] == 2 and len(new["state"]["texts"]) == 8
            assert [k for k, s in new["state"]["texts"].items() if s != letters["state"]["texts"][k]] == ["P5"]
            refuses(ValueError, review, db, "book", rev1, "approve")
            refuses(PermissionError, apply, db, "book", rev2)
            review(db, "book", rev2, "approve")
            refuses(PermissionError, apply, db, "book", rev1)
            refuses(RuntimeError, apply, db, "book", rev2, fail_at=2)
            assert count(db, "book") == 0 and record(db, "book")["status"] == "approved"
        with closing(database(path)) as db:
            result = apply(db, "book", rev2)
            assert result["status"] == "done"
            assert apply(db, "book", rev2) == result and count(db, "book") == 8
            assert dict(db.execute("SELECT target,body FROM effects WHERE id='book'")) == new["state"]["texts"]
            print("Правка и запись", [step.get("action", step["node"]) for step in result["history"]])
            print("Число строк после повторной записи", count(db, "book"))
            revoked = compensate(db, "book", rev2)
            assert compensate(db, "book", rev2) == revoked and count(db, "book") == 0
            assert count(db, "book", False) == 8 and count(db, "b") == 1
            refuses(PermissionError, apply, db, "book", rev2)


def paths():
    """По всем разрешённым путям до четырёх действий после паузы, с одной правкой P5."""
    allowed = {
        "pause": {"edit": "pause", "approve": "approved", "abort": "stop"},
        "approved": {"edit": "pause", "write": "done", "abort": "stop"},
        "done": {"write": "done", "withdraw": "cancelled"},
        "cancelled": {"withdraw": "cancelled"},
        "stop": {},
    }
    written = set()
    paths_seen = [0] * 5
    def follow(db, path):
        paths_seen[len(path)] += 1
        state = record(db, "c")
        current = state["status"]
        effects = db.execute("SELECT target,body,cancelled FROM effects WHERE id='c'").fetchall()
        # W читаем из таблицы результатов, A — из решения и истории именно этой версии.
        assert bool(effects) == (current in {"done", "cancelled"})
        if effects:
            written.add(path)
            assert state["proof"] == state["tag"]
            assert any(e.get("action") == "approve" and e["revision"] == state["rev"]
                       for e in state["history"])
            assert len(effects) == 8 and {k: v for k, v, _ in effects} == state["state"]["texts"]
            assert all(flag == int(current == "cancelled") for _, _, flag in effects)
        if len(path) == 4:
            return
        for action in ("approve", "edit", "abort", "write", "withdraw"):
            # У каждого продолжения собственная копия реальной базы.
            with closing(database(":memory:")) as copy:
                db.backup(copy)
                tag = state["tag"]
                try:
                    if action == "write":
                        row = apply(copy, "c", tag)
                    elif action == "withdraw":
                        row = compensate(copy, "c", tag)
                    else:
                        row = review(copy, "c", tag, action, "P5", "Проверить дату.")
                except (ValueError, PermissionError):
                    assert action not in allowed[current]
                    assert record(copy, "c") == state
                    assert copy.execute("SELECT target,body,cancelled FROM effects WHERE id='c'").fetchall() == effects
                    continue
                assert row["status"] == allowed[current][action]
                follow(copy, path + (action,))
    with closing(database(":memory:")) as db:
        start(db, "c", "editor")
        follow(db, ())
    assert not any(len(p) == 1 for p in written)
    assert {p for p in written if len(p) == 2} == {("approve", "write")}
    assert ("approve", "edit", "approve", "write") in written
    print("Путей длины от 0 до 4", paths_seen, "с записью", len(written))


def run():
    cases()
    revise()
    roles()
    guard()
    consistency()
    flow()
    paths()

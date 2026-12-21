"""Граф состояний, пауза, редактирование и подтверждение через локальную БД.
Всё исполняется на учебной машине. Отправка писем представлена строками в таблице.
В этой модели ведущий работает с доверенной базой через отдельный интерфейс.
Модель, тексты и инструменты чтения не получают ни соединения, ни команд ведущего.
"""
from argparse import ArgumentParser
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3

from agent_credit import CASES, RULES, tools, functions, checker
from agent_loop import batch, run_agent, scripted
from ch01 import inspect_paper, journal
from local_llm import fingerprint


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def walk(state, start, nodes, edge, budget):
    """Поле обновляется целиком. Дописать историю вправе только исполнитель графа."""
    history = []
    v = start
    for _ in range(budget):
        if v in {"pause", "stop"}:
            break
        delta = nodes[v](deepcopy(state))
        if type(delta) is not dict or not set(delta) <= set(state):
            raise ValueError("Узел должен вернуть обновления известных полей")
        state = {**state, **delta}
        target = edge(v, deepcopy(state))
        history.append({"node": v, "to": target, "fields": sorted(delta)})
        if v == "check":
            history[-1].update(draft=state["draft"], check=state["check"])
        v = target
    if v not in {"pause", "stop"}:
        v = "budget"
    return v, state, history


def sample(case, correction):
    first = ("read_rule", {"code": "R34"})
    second = (("journal", {"who": "все"}) if case == "credit"
              else ("graph", {"op": "SELECT", "source": "R34"}))
    if case == "deps":
        draft = "Прямые требования R31, R32, R33 [R34]"
    elif not correction:
        draft = "Зачёт получают Аня, Боря, Вика [R34]"
    else:
        draft = "Зачёт получают Аня, Боря [R34]"
    return scripted(batch(first, second), draft)


def collect(state):
    case = state["case"]
    if case == "editor":
        rows = {p: inspect_paper(rr)[0] for p, rr in journal().items()}
        return {"evidence": rows, "draft": sorted(p for p, issues in rows.items() if not issues)}
    note = state["check"][1] if state["check"] else ""
    # Здесь исследователь заканчивает на первом тексте. Приёмку проводит следующий узел.
    trace = run_agent(CASES[case], sample(case, note), RULES+"\n"+note, tools(), functions(),
                      lambda *_: ("принят", "передано на проверку"), max_steps=4, max_fixes=0)
    draft = trace.messages[-1]["content"] if trace.status == "принят" else ""
    return {"draft": draft, "evidence": trace.observations,
            "rounds": state["rounds"]+[trace.messages]}


def check(state):
    case = state["case"]
    if case == "editor":
        # Другой источник проверяемых результатов — запись опыта с OWL и SHACL.
        from agent_tokens import read
        m = read("editor-1")["messages"]
        violations = json.loads(m[5]["content"])
        bad = {r["статья"] for r in violations["нарушения"] if r["строгость"] == "Violation"}
        candidates = set(json.loads(m[7]["content"])["готовы"])
        valid = (json.loads(m[3]["content"])["непротиворечива"]
                 and state["draft"] == sorted(candidates-bad)
                 and state["evidence"] == {p: inspect_paper(rr)[0] for p, rr in journal().items()})
        return {"check": ["принят" if valid else "отклонён", "Сверка списка с данными OWL и SHACL"]}
    return {"check": list(checker(case)(state["draft"], state["evidence"]))}


def compose(state):
    if state["case"] == "editor":
        texts = {k: ("Передать редколлегии" if k in state["draft"] else "Проверить п. "+", ".join(issues))
                 for k, issues in state["evidence"].items()}
    else:
        texts = {"отчёт": state["draft"]}
    return {"texts": texts}


def research(case, budget=8):
    if case not in {"credit", "deps", "editor"}:
        raise ValueError("Неизвестный вопрос")
    def edge(v, s):
        if v == "check":
            if s["check"][0] == "принят":
                return "prepare"
            return "research" if 0 < len(s["rounds"]) < 3 else "stop"
        return {"research": "check", "prepare": "pause"}[v]
    initial = dict(case=case, draft=None, evidence=None, rounds=[], check=None, texts={})
    return walk(initial, "research", {"research": collect, "check": check, "prepare": compose}, edge, budget)


def database(path):
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS flow (
            id TEXT PRIMARY KEY, status TEXT, revision INTEGER, state TEXT, events TEXT, proof TEXT);
        CREATE TABLE IF NOT EXISTS effects (
            id TEXT, target TEXT, body TEXT, cancelled INTEGER DEFAULT 0, PRIMARY KEY (id,target));
    """)
    return conn


def record(db, key):
    row = db.execute("SELECT status,revision,state,events,proof FROM flow WHERE id=?", (key,)).fetchone()
    if not row:
        raise KeyError("Нет такой контрольной точки")
    status, rev, state, history, proof = row
    data = json.loads(state)
    tag = fingerprint([key, rev, data])
    return dict(id=key, status=status, rev=rev, state=data, history=json.loads(history), tag=tag, proof=proof)


def start(db, key, case, budget=8):
    status, state, events = research(case, budget)
    with db:
        db.execute("INSERT INTO flow VALUES (?,?,1,?,?,NULL)", (key, status, encode(state), encode(events)))
    return record(db, key)


def review(db, key, tag, action, target=None, note=None):
    """Отдельный интерфейс ведущего. Свежая версия и полный текст явно сопоставляются с показанными."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        row = record(db, key)
        if row["status"] not in ("pause", "approved") or tag != row["tag"]:
            raise ValueError("Покажите актуальное состояние")
        data, log, rev = row["state"], row["history"], row["rev"]
        event = {"node": "review", "action": action, "revision": rev}
        proof = None
        if action == "edit":
            if target not in data["texts"] or type(note) is not str or not 0 < len(note.strip()) <= 300:
                raise ValueError("Проверьте адрес и длину примечания")
            data["texts"][target] += "\nПримечание редактора. "+note.strip()
            event.update(target=target, note=note.strip())
            rev += 1
            status = "pause"
        elif action == "approve":
            if row["status"] != "pause" or check(data)["check"][0] != "принят":
                raise ValueError("Нужна успешная проверка проекта")
            proof, status = tag, "approved"
        elif action == "abort":
            status = "stop"
        else:
            raise ValueError("Разрешены edit, approve и abort")
        db.execute("UPDATE flow SET status=?,revision=?,state=?,events=?,proof=? WHERE id=?",
                   (status, rev, encode(data), encode(log+[event]), proof, key))
    return record(db, key)


def apply(db, key, tag, *, fail_at=None):
    with db:
        db.execute("BEGIN IMMEDIATE")
        r = record(db, key)
        if r["proof"] != tag or tag != r["tag"] or r["status"] not in {"approved", "done"}:
            raise PermissionError("Нужна одобренная версия")
        if r["status"] == "done":
            return r
        for i, (target, body) in enumerate(sorted(r["state"]["texts"].items()), 1):
            if fail_at == i:
                raise RuntimeError("Учебное прерывание внутри транзакции")
            db.execute("INSERT INTO effects(id,target,body) VALUES (?,?,?)", (key, target, body))
        events = r["history"]+[dict(node="write", revision=r["rev"])]
        db.execute("UPDATE flow SET status='done',events=? WHERE id=?", (encode(events), key))
    return record(db, key)


def compensate(db, key, tag):
    """Отметить пакет отозванным по отдельному решению ведущего. Сохраняет прежний текст и след."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        r = record(db, key)
        if r["status"] not in ("done", "cancelled") or tag != r["proof"] or tag != r["tag"]:
            raise PermissionError("Сверьте выполненную операцию")
        if r["status"] == "cancelled":
            return r
        db.execute("UPDATE effects SET cancelled=1 WHERE id=?", (key,))
        log = r["history"]+[dict(node="withdraw", revision=r["rev"])]
        db.execute("UPDATE flow SET status='cancelled',events=? WHERE id=?", (encode(log), key))
    return record(db, key)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("db", type=Path)
    p.add_argument("key")
    p.add_argument("command", choices=["credit", "deps", "editor", "show", "approve", "abort",
                                       "edit", "write", "withdraw"])
    p.add_argument("tag", nargs="?")
    p.add_argument("--target")
    p.add_argument("--note")
    a = p.parse_args()
    with closing(database(a.db)) as db:
        if a.command in {"credit", "deps", "editor"}:
            r = start(db, a.key, a.command)
        elif a.command == "show":
            r = record(db, a.key)
        elif a.command == "write":
            r = apply(db, a.key, a.tag)
        elif a.command == "withdraw":
            r = compensate(db, a.key, a.tag)
        else:
            r = review(db, a.key, a.tag, a.command, a.target, a.note)
        print(json.dumps(r, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

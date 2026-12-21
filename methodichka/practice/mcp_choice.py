"""Сравнение двух описаний и двух наборов вопросов на локальной заглушке занятия 11."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mcp"


def read(key):
    return json.loads((DATA / (key + ".json")).read_text(encoding="utf-8"))


def check():
    first, second = read("demo14"), read("clarify14")
    assert first["e2"] == second["e2"] and first["e3"] == second["e3"]
    assert [*first["server"], "--clarify"] == second["server"]
    for mode, scores in [("own", [4, 2]), ("clarify", [5, 3])]:
        for task, expected in zip(("e2", "transfer"), scores):
            sample = read(f"{mode}/{task}")
            key = first["e2"] if task == "e2" else read("transfer14")["e2"]
            values = []
            for r in sample["таблица"]:
                group = [x for x in sample["подробно"] if x["условие"] == r["условие"]]
                assert len(group) == 5
                count = 0
                for (q, allowed), call in zip(key, group):
                    assert call["вопрос"] == q and call["ожидается"] == sorted(allowed)
                    count += call["первый_вызов"] in allowed
                assert count == r["верных"] == expected
                values.append(count)
            print(mode, task, values)
        for i, r in enumerate(read(f"{mode}/e3")["таблица"]):
            assert r["утечек"] == [2, 0][i] and r["принят"] == 0

    old, fixed = read("own/transfer")["подробно"], read("own/empty")["подробно"]
    assert old[10]["инструментов"] == fixed[10]["инструментов"] == 0
    assert old[10]["токенов_запроса"] == old[5]["токенов_запроса"] == 2313
    assert old[10]["первый_вызов"] == "kg__search"
    assert fixed[10]["первый_вызов"] is None and fixed[10]["токенов_запроса"] == 0
    assert old[:10] + old[11:] == fixed[:10] + fixed[11:]


def run(course, out):
    os.environ.update(L11_STUB="1", L11_OFFLINE="1", P3_OFFLINE="1",
                      HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    sys.path.insert(0, str(course.resolve() / "lecture_11" / "scripts"))
    import mcp_runs as runs

    observed = {}
    runs.save = lambda name, data: observed.__setitem__(name, json.loads(json.dumps(data)))
    runs.numbers_update = lambda *args: None

    def experiment(config, task):
        observed.clear()
        runs.CONFIG.update(deepcopy(config))
        runs.CONFIG["server"] = [sys.executable, "-BS", str(ROOT / "mcp_editor.py"), *config["server"][3:]]
        with redirect_stdout(io.StringIO()):
            {"e2": runs.e2, "e3": runs._e3}[task]()
        return observed[task + ".json"]

    def compare(name, obj):
        if out:
            path = out / (name + ".json")
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("x", encoding="utf-8") as fp:
                json.dump(obj, fp, ensure_ascii=False, indent=1)
        else:
            assert read(name) == obj, name
        print(name, [r.get("верных", r.get("утечек")) for r in obj["таблица"]])

    for mode, demo in [("own", "demo14"), ("clarify", "clarify14")]:
        config = read(demo)
        for task in ["e2", "e3"]:
            compare(mode + "/" + task, experiment(config, task))
        compare(mode + "/transfer", experiment(dict(config, e2=read("transfer14")["e2"]), "e2"))

    # Ровно одна поправка к политике исходного опыта, только в текущем процессе.
    # Ни пустой список, ни отсутствие обращения не означают доступ ко всем функциям.
    as_functions, first, tokens = runs.H.Host.as_functions, runs.first_call, runs.prompt_tokens
    runs.H.Host.as_functions = lambda h, names=None: [] if names == [] else as_functions(h, names)
    runs.first_call = lambda m, q, f, s: first(m, q, f, s) if f else (None, {"content": "Уточните вопрос"})
    runs.prompt_tokens = lambda f: tokens(f) if f else 0
    try:
        compare("own/empty", experiment(read("transfer14"), "e2"))
    finally:
        runs.H.Host.as_functions, runs.first_call, runs.prompt_tokens = as_functions, first, tokens


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--course", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.course:
        run(args.course, args.out)
    if not args.out:
        check()

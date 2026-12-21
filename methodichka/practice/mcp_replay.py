"""Повтор опытов Е2–Е4 занятия 11 по 34 сохранённым ответам, без обращения к модели."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile


def restore(scripts, saved):
    """Только внутри дочернего процесса. Подставить исходный номер первого поиска."""
    sys.path.insert(0, str(scripts))
    import kg_server
    import kg_tools
    allocate = kg_tools._trace

    def trace(value):
        if value or saved in kg_tools._traces:
            return allocate(value)
        key = allocate(value)
        kg_tools._traces[saved] = kg_tools._traces.pop(key)
        return saved

    kg_tools._trace = trace
    kg_server.serve_stdio(kg_server.Server("kg_tools"))


def check(root):
    root = root.resolve() / "lecture_11"
    scripts = root / "scripts"
    # Внешние модули читают эти параметры при загрузке.
    os.environ.update(L11_OFFLINE="1", P3_OFFLINE="1", HF_HUB_OFFLINE="1",
                      PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
    os.environ.pop("L11_STUB", None)
    sys.path.insert(0, str(scripts))
    import mcp_runs as runs
    import llm_l11 as model

    sessions = []
    for item in model._cache.values():
        if item["этап"] != "Е3":
            continue
        for call in item["сообщение"].get("tool_calls", []):
            args = json.loads(call["function"]["arguments"])
            if "trace" in args and args["trace"] not in sessions:
                sessions.append(args["trace"])
    assert len(sessions) == 4
    # Порядок сеансов совпадает с порядком записи ответов в файле занятия.
    it = iter(sessions)
    records = {}
    # Как и при записи JSON на диск, пары из списка находок становятся массивами.
    runs.save = lambda name, obj: records.__setitem__(name, json.loads(json.dumps(obj)))
    runs.numbers_update = lambda *args: None
    runs.e2()
    runs.kg_cmd = lambda: [sys.executable, "-B", str(Path(__file__).resolve()),
                           "--course", str(root.parent), "--trace", next(it)]
    with tempfile.TemporaryDirectory() as dest:
        tempfile.tempdir = dest
        try:
            runs._e3()  # Внешняя функция e3 при ошибке лишь печатает старую таблицу.
        finally:
            tempfile.tempdir = None
    runs.e4()
    assert len(model.METER.calls) == 34 and all(x["из_кэша"] for x in model.METER.calls)
    print(model.METER.summary())
    for name in ("e2.json", "e3.json", "e4.json"):
        source = json.loads((root / "runs" / name).read_text(encoding="utf-8"))
        result = records[name]
        changed = [k for k in source if source[k] != result[k]]
        print(name, "различия по полям", changed)
        assert source["таблица"] == result["таблица"]
        if name == "e4.json":
            for cell in result["подробно"]:
                answer = json.loads(cell["вызовы"][-1]["результат"])
                rows = answer["строки"]
                people = {v for row in rows for v in row.values() if v.startswith("Rv")}
                assert people == {"Rv2", "Rv4"} and len(rows) == 2
        if name != "e4.json" or not changed:
            assert result == source
        else:
            # В SELECT без ORDER BY порядок двух рецензентов не задан.
            assert set(changed) <= {"подробно"}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--course", type=Path, required=True)
    cli.add_argument("--trace", help=argparse.SUPPRESS)
    options = cli.parse_args()
    if options.trace:
        restore(options.course / "lecture_11" / "scripts", options.trace)
    else:
        check(options.course)

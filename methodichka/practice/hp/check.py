"""Сначала запустите с исходным курсом. После расширения тот же тест должен пройти."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ.update(P3_OFFLINE="1", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")


def content(result):
    return result.get("structuredContent") or json.loads(result["content"][0]["text"])


def contract(root):
    from mcp_client import StdioClient, MCPError
    c = StdioClient([sys.executable, "-B", str(root / "scripts/kg_server.py")],
                    stderr=subprocess.DEVNULL, cwd=str(root))
    try:
        assert c.connect() == "2026-07-28"
        tools = {t["name"]: t for t in c.list_tools()}
        name = "common_chapters"
        assert name in tools, "Сервер не объявил common_chapters"
        tool = tools[name]
        valid = dict(first="Гарри Поттер", second="Добби")
        assert set(tool["inputSchema"]["required"]) == set(valid)
        assert tool["inputSchema"]["additionalProperties"] is False
        assert tool["annotations"]["readOnlyHint"]
        both = content(c.call_tool(name, valid))
        chapters = json.loads((root / "data/chapters.json").read_text(encoding="utf-8"))
        expected = {r["id"]: r for r in chapters if {"Гарри_Поттер", "Добби"} <= set(r["cast"])}
        assert len(expected) == both["число"] == len(both["главы"]) == 14
        for r in both["главы"]:
            chapter = expected.pop(r["id"])
            assert (r["название"], r["источник"], r["правка"]) == (
                chapter["title"], chapter["url"], chapter["revid"])
        assert not expected
        reverse = content(c.call_tool(name, dict(first="Добби", second="Гарри Поттер")))
        assert reverse["главы"] == both["главы"] and reverse["trace"] != both["trace"]
        answer = "Гарри Поттер и Добби действуют вместе в 14 главах."
        def verify(trace, text):
            r = c.call_tool("verify_answer", {"trace": trace, "answer": text})
            return content(r)["итог"]
        assert verify(both["trace"], answer) == "принят"
        assert verify(both["trace"], answer.replace("14", "15")) == "отклонён"
        for bad in [dict(first="Гарри Поттер"), dict(valid, count=1), dict(valid, first=6),
                    dict(valid, second=" "), dict(valid, second="Слизерин"),
                    dict(valid, second="Грозный Глаз"), dict(valid, second="Гарри Поттер"), dict(valid, second="Кто-то без статьи")]:
            result = c.call_tool(name, bad)
            assert result.get("isError") and content(result)["ошибка"]
            if "second" not in bad:
                print("Неполный запрос", content(result)["ошибка"])
        try:
            c.call_tool("common_chapter", valid)
        except MCPError as error:
            assert error.error["code"] == -32602
        else:
            raise AssertionError("Ожидалась ошибка протокола")
        print("Сервер проверен. Общих глав", both["число"], "проверены обратный порядок и ошибки")
    finally:
        c.close()


def lesson():
    import hp_agent as agent
    import hp_memory as memory
    h = agent.Host()
    try:
        assert "hp__common_chapters" in h.tools
        with TemporaryDirectory() as folder:
            path = Path(folder) / "skills.jsonl"
            book = memory.LongTermMemory(path)
            prompts = ["Какой предмет преподавал в Хогвартсе Гораций Слизнорт?",
                       "Какой предмет преподавала в Хогвартсе Помона Стебль?",
                       "Кто убил Альбуса Дамблдора?"]
            for i, prompt in enumerate(prompts):
                start = len(h.log)
                row = agent.lesson(h, memory.LongTermMemory(path), prompt)
                methods = [n.removeprefix("hp__") for n, _, _ in h.log[start:]]
                print(prompt, methods, row)
                assert row["итог"] == "принят"
                assert row["навык"] is (i == 1)
                assert methods == [["search", "get_entity", "verify_answer"],
                                   ["get_entity", "verify_answer"], ["search", "verify_answer"]][i]
                assert ["Зельеварение", "Травология", "Снегг"][i] in row["ответ"]
                assert row["ответ"] == h.log[-1][1]["answer"]
                assert h.log[-1][2]["итог"] == "принят"
                if i == 1:
                    assert "[" not in row["ответ"] and "Помона Стебль" in row["ответ"]
            assert len(memory.LongTermMemory(path).records) == 1
            assert not book.records  # первая копия памяти сама не обновилась
            # На тех же вопросах исключаем перенос записи, сохраняя все остальные шаги.
            for i, prompt in enumerate(prompts):
                start = len(h.log)
                row = agent.lesson(h, memory.LongTermMemory(), prompt)
                methods = [name.removeprefix("hp__") for name, _, _ in h.log[start:]]
                assert not row["навык"] and row["итог"] == "принят"
                assert ["Зельеварение", "Травология", "Снегг"][i] in row["ответ"]
                assert row["ответ"] == h.log[-1][1]["answer"]
                assert methods == (["search", "get_entity", "verify_answer"] if i < 2 else
                                   ["search", "verify_answer"])
                if i == 1:
                    assert "[Помона_Стебль#4507]" in row["ответ"]
                print("Без переноса записи", methods, row)
            # Имитируем отказ проверяющего. Ни выдать ответ, ни запомнить навык нельзя.
            call = h.call
            def reject(name, args):
                if name == "hp__verify_answer":
                    return {"итог": "отклонён"}
                return call(name, args)
            h.call = reject
            fresh = memory.LongTermMemory()
            row = agent.lesson(h, fresh, prompts[0])
            assert row["итог"] == "отклонён" and not row.get("ответ") and not fresh.records
    finally:
        h.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--course", type=Path, required=True)
    root = p.parse_args().course.resolve() / "lecture_12"
    sys.path.insert(0, str(root / "scripts"))
    contract(root)
    lesson()

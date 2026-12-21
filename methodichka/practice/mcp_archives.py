"""Протоколы трёх занятий. Каталоги серверов и повторы операций в отдельном временном архиве."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def test(base, store):
    s = base.resolve() / "lecture_11" / "scripts"
    sys.path.insert(0, str(s))
    from mcp_client import StdioClient
    hp = base.resolve() / "lecture_12" / "scripts"
    agent = base.resolve() / "lecture_9" / "agent"
    os.environ.update(P3_OFFLINE="1", HF_HUB_OFFLINE="1", L11_OFFLINE="1",
                      PYTHONDONTWRITEBYTECODE="1", HP_MEMORY_STORE=str(store))
    paths = {"p2": [agent/"mcp_server.py"], "kg": [s/"kg_server.py"],
             "hp": [hp/"kg_server.py", "--module", "hp_tools"],
             "mem": [hp/"kg_server.py", "--module", "memory_tools"]}
    for alias, argv in paths.items():
        c = StdioClient([sys.executable, "-B", *map(str, argv)], timeout=120)
        try:
            version = c.connect()
            ts = c.list_tools()
            print(alias, version, [x["name"] for x in ts])
            if alias == "p2":
                assert c.transcript[1][1]["error"]["code"] == -32601 and not c.modern
                continue
            assert c.modern and version == "2026-07-28"
            assert all(t["inputSchema"]["additionalProperties"] is False for t in ts)
            if alias == "kg":
                assert len(ts) == 5
                print(c.request("server/discover")["supportedVersions"])
            if alias == "hp":
                assert len(ts) == 6 and all(t["annotations"]["readOnlyHint"] for t in ts)
                print([r["uri"] for r in c.list_resources()])
                print([r["uriTemplate"] for r in c.list_resource_templates()])
                print([t["name"] for t in c.list_prompts()])
                contents = c.read_resource("hp://books")["contents"][0]["text"]
                books = sum(s.startswith("## ") for s in contents.splitlines())
                chapters = sum(s.startswith("- ") for s in contents.splitlines())
                print("hp://books", books, "книг", chapters, "глав")
                assert (books, chapters) == (7, 199)
                assert len(c.read_resource("hp://entity/Гарри_Поттер")["contents"]) == 1
            if alias == "mem":
                assert len(ts) == 3
                def remember(text, **kwargs):
                    args = dict(text=text, kind="предпочтение", source="пользователь", **kwargs)
                    return c.call_tool("remember", args)["structuredContent"]["запись"]

                first = remember("Северус", key="hero")
                assert first == remember("Северус", key="hero")
                second = remember("Полумна", key="hero")
                assert first != second
                # Запоздалый повтор первого сообщения записывает третью версию.
                late = remember("Северус", key="hero")
                assert late not in (first, second)
                for _ in range(2):
                    c.call_tool("forget", {"id": late})
                assert remember("Текст без ключа") != remember("Текст без ключа")
                entries = [json.loads(s) for s in store.read_text(encoding="utf-8").splitlines()]
                assert len(entries) == 5
                print([(e["id"], e["текст"], e["действует"]) for e in entries])
                assert [e["id"] for e in entries if e["действует"] and e.get("ключ")] == [second]
        finally:
            c.close()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--course", type=Path, required=True)
    args = cli.parse_args()
    with TemporaryDirectory() as folder:
        test(args.course, Path(folder)/"archive.jsonl")

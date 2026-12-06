#!/usr/bin/env python3
"""Проверка практикума 2 без ключа и без сети: python3 tests/test_practice2.py [--goose]

1. инструменты агента редактора на данных курса;
2. верификатор: принят, отклонён, отказ;
3. все сценарии обоих агентов на заглушке и ожидаемый итог проверки;
4. сервер MCP по stdio: initialize, tools/list, tools/call, verify_answer по протоколу сервера;
5. путь к Яндексу: ask.run с провайдером yandex идёт на поддельный OpenAI-совместимый сервер, проверяются URI модели,
   заголовки Authorization и OpenAI-Project, описания инструментов и разбор tool_calls;
6. с ключом --goose: Goose с поддельной моделью и сервером курса, AGENTS.md в системной подсказке.
"""
import contextlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
FAILS = []


def ok(cond, text):
    print(("  ok    " if cond else "  СБОЙ  ") + text)
    if not cond:
        FAILS.append(text)


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def fake_server(plan, log):
    p = pathlib.Path(tempfile.mkdtemp()) / "plan.json"
    p.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    srv = subprocess.Popen([sys.executable, str(HERE / "fake_openai.py"), "--plan", str(p), "--log", str(log)],
                           stdout=subprocess.PIPE, universal_newlines=True)
    return srv, int(srv.stdout.readline().strip())


def requests(log):
    return [json.loads(l) for l in pathlib.Path(log).read_text(encoding="utf-8").splitlines()] if pathlib.Path(log).exists() else []


def test_tools():
    print("1. инструменты агента редактора")
    import tools_editor as t
    ok(t.search_vectors("Сколько недель даётся на подготовку отзыва", 1)[0]["запись"] == "R66",
       "search_vectors: на вопросе о сроке первая запись R66")
    ok("R66" not in [x["запись"] for x in t.search_words("Сколько недель даётся на подготовку отзыва", 3)],
       "search_words: на том же вопросе R66 нет в первой тройке, общих основ нет")
    ok({x["запись"] for x in t.graph_deps("R65")["зависит_от"]} == {"S06", "R61", "R64", "T10"}, "graph_deps(R65): S06, R61, R64, T10")
    ok(len(t.graph_deps("R65", all_levels=True)["зависит_от"]) == 14, "graph_deps(R65, all_levels): 14 записей")
    ok(t.ready_articles()["готовы"] == ["P1", "P2", "P5", "P7"], "ready_articles: P1, P2, P5, P7")
    ok(t.validate_data()["статьи_с_нарушениями"] == ["P3", "P4", "P5", "P8"], "validate_data: нарушения у P3, P4, P5, P8")
    ok(t.article_reviews("Р5")["строки"][0]["дней до сдачи"] == 27, "article_reviews: P5 кириллицей, рецензия Rv3 сдана на 27-й день")
    ok("ошибка" in t.sparql_query("DELETE WHERE { ?s ?p ?o }"), "sparql_query: запрос на изменение отклонён")


def test_verify():
    print("2. верификатор")
    import tools_editor as t
    from verify import check
    res = [("ready_articles", "{}", '{"готовы": ["P1", "P2", "P5", "P7"]}'),
           ("validate_data", "{}", '{"статьи_с_нарушениями": ["P3", "P4", "P5", "P8"], "нарушения": [{"статья": "P5", "запись": "R66"}]}')]
    ok(check("Готовы к решению: P1, P2, P7\nP5 сдана позже срока [P5] [R66].", res, t)["итог"] == "принят", "решение совпало, ссылки в протоколе: принят")
    ok(check("Готовы к решению: P1, P2, P5, P7\nP5 готова [P5].", res, t)["итог"] == "отклонён", "лишняя P5 в решении: отклонён")
    ok(check("Три недели [R66].", [], t)["итог"] == "отклонён", "ссылка без вызова инструмента: отклонён")
    ok(check("В данных ответа нет.", [], t)["итог"] == "отказ", "честный отказ: отказ")


def test_scenarios():
    print("3. сценарии на заглушке")
    import ask
    expect = {("editor", "готовность"): "принят", ("editor", "срок"): "принят", ("editor", "зависимости"): "принят",
              ("editor", "P5"): "принят", ("editor", "нет ответа"): "отказ", ("editor", "память"): "отклонён",
              ("onegin", "ответ"): "принят", ("onegin", "цепочка"): "принят", ("onegin", "память"): "отклонён"}
    for (d, s), want in expect.items():
        dom = ask.load_domain(d)
        rec = quiet(ask.run, dom.SCENARIOS[s][0], d, ask.stub_llm(dom, s), "заглушка")
        ok(rec["проверка"]["итог"] == want, f"{d} / {s}: итог {rec['проверка']['итог']}, ожидался {want}")


def test_mcp():
    print("4. сервер MCP")
    from mcp_probe import StdioClient
    c = StdioClient([sys.executable, str(ROOT / "mcp_server.py")], show=False)
    tools = [x["name"] for x in c.request("tools/list")["result"]["tools"]]
    ok(len(tools) == 10 and "verify_answer" in tools, f"tools/list: {len(tools)} инструментов, есть verify_answer")
    deps = c.call("graph_deps", record_id="R65")
    ok(len(deps["зависит_от"]) == 4, "tools/call graph_deps")
    v = c.call("verify_answer", answer="Требование 6.5 зависит от раздела 6 [S06], срок 21 день [R66].")
    ok(v["итог"] == "отклонён" and v["нет в протоколе"] == ["R66"], "verify_answer по протоколу сервера: R66 не вызывалась")
    ok("error" in c.request("tools/call", {"name": "rm_rf", "arguments": {}}), "неизвестный инструмент: ошибка протокола")
    c.close()
    c2 = StdioClient([sys.executable, str(ROOT / "mcp_server.py"), "--domain", "onegin"], show=False)
    ok(c2.call("graph_search", query="Как Онегин ответил на письмо Татьяны")["строфы"][0]["строфа"] == "4.XII",
       "сервер «Онегина»: graph_search находит 4.XII")
    c2.close()


def test_yandex_path():
    print("5. путь к Яндексу через поддельный сервер")
    import ask
    import llm_p2
    log = pathlib.Path(tempfile.mkdtemp()) / "req.jsonl"
    plan = {"calls": [["graph_deps", {"record_id": "R65"}]],
            "answer": "Требование 6.5 зависит от раздела 6 [S06], требований 6.1 [R61] и 6.4 [R64] и термина «решение» [T10]."}
    srv, port = fake_server(plan, log)
    env = {"YANDEX_CLOUD_API_KEY": "fake-key", "YANDEX_CLOUD_FOLDER": "b1gfake", "YANDEX_BASE_URL": f"http://127.0.0.1:{port}/v1"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        llm, label = llm_p2.pick_llm("yandex")
        rec = quiet(ask.run, "На какие положения опирается требование 6.5?", "editor", llm, label)
    finally:
        srv.terminate()
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    reqs = requests(log)
    ok(len(reqs) == 2, f"два запроса к модели: вызов инструмента и ответ (было {len(reqs)})")
    ok(reqs and reqs[0]["body"]["model"] == "gpt://b1gfake/yandexgpt-5.1", "URI модели gpt://<каталог>/yandexgpt-5.1")
    ok(reqs and reqs[0]["authorization"] == "Bearer fake-key", "ключ передан заголовком Authorization: Bearer")
    ok(reqs and reqs[0]["openai_project"] == "b1gfake", "каталог передан заголовком OpenAI-Project")
    ok(reqs and len(reqs[0]["body"]["tools"]) == 10 and reqs[0]["body"]["tool_choice"] == "auto", "10 описаний инструментов, tool_choice=auto")
    ok(reqs and reqs[0]["body"]["messages"][0]["content"].startswith("# Ассистент редактора"), "системная подсказка: AGENTS.md")
    ok(rec["проверка"]["итог"] == "принят", f"итог проверки: {rec['проверка']['итог']}")
    ok(rec["расход"]["вызовов модели"] == 2, "учёт расхода: два вызова модели")
    calls = llm_p2.text_calls("\n[TOOL_CALL_START]check_consistency\n[TOOL_CALL_START]graph_deps {\"record_id\": \"R65\"}",
                              ask.load_domain("editor").TOOLS)
    ok(bool(calls) and [c["function"]["name"] for c in calls] == ["check_consistency", "graph_deps"]
       and json.loads(calls[1]["function"]["arguments"]) == {"record_id": "R65"}
       and llm_p2.text_calls("[TOOL_CALL_START]нет_такого", ask.load_domain("editor").TOOLS) is None,
       "вызовы, записанные текстом с меткой [TOOL_CALL_START], разобраны в tool_calls")


def goose_bin():
    for p in (os.environ.get("GOOSE_BIN"), ROOT / ".tools" / "goose", ROOT.parent.parent / "goose-tutorial" / ".tools" / "goose",
              ROOT.parent.parent / "ai4science-razbor" / "build" / ".tools" / "goose"):
        if p and pathlib.Path(p).exists():
            return str(p)
    return None


def test_goose():
    print("6. Goose с сервером курса и поддельной моделью")
    goose = goose_bin()
    if not goose:
        print("  пропуск: Goose не найден, запустите ./install_goose.sh")
        return
    box = pathlib.Path(tempfile.mkdtemp(prefix="goose-p2-"))
    log = box / "req.jsonl"
    answer = "Готово: требование 6.5 зависит от раздела 6 [S06] и требования 6.1 [R61]."
    srv, port = fake_server({"calls": [["graph_deps", {"record_id": "R65"}], ["verify_answer", {"answer": answer}]],
                             "answer": answer}, log)
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    env.update({"GOOSE_PROVIDER": "openai", "OPENAI_HOST": f"http://127.0.0.1:{port}", "OPENAI_BASE_PATH": "/v1/chat/completions",
                "OPENAI_API_KEY": "fake-key", "OPENAI_PROJECT": "b1gfake", "GOOSE_MODEL": "gpt://b1gfake/yandexgpt-5.1",
                "GOOSE_MODE": "auto", "GOOSE_CONTEXT_LIMIT": "32768", "GOOSE_MAX_TOKENS": "2000", "GOOSE_MAX_TURNS": "10",
                "GOOSE_PATH_ROOT": str(box / ".goose"), "GOOSE_TELEMETRY_ENABLED": "false", "GOOSE_DISABLE_KEYRING": "1",
                "GOOSE_DISABLE_SESSION_NAMING": "1", "NO_COLOR": "1"})
    cmd = [goose, "run", "--no-session", "--no-profile", "--with-extension", f"kurs:{sys.executable} {ROOT / 'mcp_server.py'}",
           "-t", "На какие положения опирается требование 6.5?"]
    try:
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, timeout=240)
        out = p.stdout
    finally:
        srv.terminate()
    reqs = [r for r in requests(log) if r["body"].get("tools")]
    version = subprocess.run([goose, "--version"], stdout=subprocess.PIPE, universal_newlines=True, env=env).stdout.strip()
    print("  Goose:", version)
    ok(answer in out, "ответ модели напечатан Goose")
    names = [t["function"]["name"] for t in reqs[0]["body"]["tools"]] if reqs else []
    ok("kurs__graph_deps" in names and "kurs__verify_answer" in names, f"инструменты сервера видны модели: {len(names)} шт.")
    first = reqs[0]["body"]["messages"][0] if reqs else {}
    sys_text = first.get("content") if isinstance(first.get("content"), str) else json.dumps(first.get("content"), ensure_ascii=False)
    ok("Ассистент редактора сборника" in (sys_text or ""), "AGENTS.md из рабочей папки попал в системную подсказку")
    print("  роль системной подсказки:", first.get("role"), "| символов:", len(sys_text or ""))
    tool_msgs = [m for m in (reqs[-1]["body"]["messages"] if reqs else []) if m.get("role") == "tool"]
    ok(any("S06" in json.dumps(m, ensure_ascii=False) for m in tool_msgs), "результат graph_deps вернулся модели")
    (box / "goose_out.txt").write_text(out, encoding="utf-8")
    print("  вывод Goose и журнал запросов:", box)


if __name__ == "__main__":
    test_tools()
    test_verify()
    test_scenarios()
    test_mcp()
    test_yandex_path()
    if "--goose" in sys.argv:
        test_goose()
    print("\nсбоев:", len(FAILS))
    sys.exit(1 if FAILS else 0)

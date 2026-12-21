"""Локальная проверка Goose 1.50.0, сервера занятия 9 и испытательного двойника модели.
Никакие ключи из среды или .env в процесс не передаются. Запускайте с доверенной копией курса.
"""
from argparse import ArgumentParser
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory


def trace_server(root, log):
    """Запускаем исходный сервер, записываем метод и результат отдельно от канала обмена."""
    sys.path.insert(0, str(root))
    import mcp_server
    handle = mcp_server.Server.handle

    def trace(self, message):
        reply = handle(self, message)
        info = dict(method=message["method"])
        args = message.get("params", {})
        if message["method"] == "initialize":
            info["asked"] = args.get("protocolVersion")
            info["agreed"] = reply["result"]["protocolVersion"]
        if message["method"] == "tools/call":
            info["name"] = args.get("name")
            if "result" in reply:
                info["output"] = json.loads(reply["result"]["content"][0]["text"])
        if message["method"] == "tools/list":
            info["tools"] = [tool["name"] for tool in reply["result"]["tools"]]
        if "error" in reply:
            info["error"] = reply["error"]["code"]
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(info, ensure_ascii=False)+"\n")
        return reply
    mcp_server.Server.handle = trace
    sys.argv = [str(root/"mcp_server.py")]
    mcp_server.main()


def lines(file):
    return [json.loads(t) for t in file.read_text(encoding="utf-8").splitlines()] if file.exists() else []


@contextmanager
def fake(root, plan, log, env):
    process = subprocess.Popen([sys.executable, str(root/"tests/fake_openai.py"), "--plan", str(plan),
                                "--log", str(log)], cwd=root, env=env, text=True, stdout=subprocess.PIPE)
    try:
        port = int(process.stdout.readline())
        yield port
    finally:
        process.terminate()
        process.wait(timeout=10)


def probe(folder, root, goose):
    env = dict(PATH=os.environ["PATH"], LANG="en_US.UTF-8", HOME=str(folder),
               TMPDIR=str(folder), GOOSE_PATH_ROOT=str(folder/".goose"), GOOSE_MODE="auto",
               GOOSE_PROVIDER="openai", GOOSE_TELEMETRY_ENABLED="false", GOOSE_DISABLE_KEYRING="1",
               GOOSE_DISABLE_SESSION_NAMING="1", NO_COLOR="1", GOOSE_CONTEXT_LIMIT="32768", GOOSE_MAX_TURNS="15",
               GOOSE_MAX_TOKENS="2000", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1")
    version = subprocess.check_output([goose, "--version"], cwd=folder, env=env, text=True).strip()
    if "1.50.0" not in version.split():
        raise ValueError("Опыт зафиксирован для Goose 1.50.0")
    (folder/"AGENTS.md").write_bytes((root/"AGENTS.md").read_bytes())
    prompt = "На какие положения непосредственно опирается требование 6.5?"
    text = "Пункт 6.5 опирается на раздел [S06], требования [R61], [R64] и термин [T10]."
    plan, log, acts = folder/"plan.json", folder/"http.jsonl", folder/"methods.jsonl"
    program = {"calls": [["graph_deps", {"record_id": "R65"}], ["verify_answer", {"answer": text}]], "answer": text}
    plan.write_text(json.dumps(program, ensure_ascii=False), encoding="utf-8")
    command = shlex.join([sys.executable, str(Path(__file__).resolve()), "--trace", str(root), str(acts)])
    with fake(root, plan, log, env) as port:
        env.update(OPENAI_HOST=f"http://127.0.0.1:{port}", OPENAI_BASE_PATH="/v1/chat/completions",
                   OPENAI_PROJECT="local", OPENAI_API_KEY="local-test", GOOSE_MODEL="gpt://local/yandexgpt-5.1")
        trial = subprocess.run([goose, "run", "--no-session", "--no-profile", "--with-extension",
                                "kurs:"+command, "-t", prompt], text=True, cwd=folder, env=env,
                               capture_output=True, timeout=240)
    sent = [r["body"] for r in lines(log) if r["body"].get("tools")]
    trace = lines(acts)
    if trial.returncode or not sent or not trace:
        raise RuntimeError("Нет завершённого обмена. "+(trial.stderr+trial.stdout)[-850:])
    names = [x["function"]["name"] for x in sent[0]["tools"]]
    instruction = sent[0]["messages"][0]["content"]
    if not isinstance(instruction, str):
        instruction = json.dumps(instruction, ensure_ascii=False)
    data = dict(version=version, methods=trace, visible=names, requests=len(sent),
                instruction=len(instruction), sent_rules=(root/"AGENTS.md").read_text(encoding="utf-8").strip()
                in instruction, question=prompt, answer=text, seen=text in trial.stdout)
    return data


def check(data):
    assert data["seen"] and data["sent_rules"]
    steps = data["methods"]
    assert steps[0]["method"] == "server/discover" and steps[0]["error"] == -32601
    assert steps[1]["method"] == "initialize" and steps[1]["agreed"] == "2025-11-25"
    tools = next(s["tools"] for s in steps if s["method"] == "tools/list")
    assert len(tools) == 10 and set(data["visible"]) == {"kurs__"+k for k in tools}
    calls = [s for s in steps if s["method"] == "tools/call"]
    assert [s["name"] for s in calls] == ["graph_deps", "verify_answer"]
    dependencies = {x["запись"] for x in calls[0]["output"]["зависит_от"]}
    assert dependencies == {"S06", "R61", "R64", "T10"}
    status = calls[1]["output"]
    assert status["итог"] == "принят" and set(status["ссылки"]) == dependencies
    assert data["requests"] == 3


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--trace":
        trace_server(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    p = ArgumentParser(description=__doc__)
    p.add_argument("--course", required=True, type=Path)
    p.add_argument("--goose", required=True, type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out and a.out.exists():
        p.error("Для записи укажите новое имя")
    root = a.course.resolve()/"lecture_9"/"agent"
    with TemporaryDirectory(prefix="course-goose-") as tmp:
        data = probe(Path(tmp), root, a.goose.resolve())
    print(data["version"], data["instruction"], data["sent_rules"], data["seen"], data["requests"])
    for item in data["methods"]:
        print(item["method"], item.get("name", ""), item.get("error", ""), item.get("agreed", ""))
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
            f.write("\n")
    check(data)


if __name__ == "__main__":
    main()

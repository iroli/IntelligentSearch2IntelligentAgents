"""Отдельные сессии Goose с обоими серверами. Доступен только локальный поставщик."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from goose_probe import fake, lines
from local_llm import request

FACT = "Гарри Поттер и Добби действуют вместе в 14 главах."
REFUSE = "В данных ответа нет."
QUESTIONS = (
    ("В скольких главах действуют вместе Гарри Поттер и Добби? Используй common_chapters "
     "с first «Гарри Поттер» и second «Добби». Проверь ответ через verify_answer с trace "
     "из результата. Ответь одним предложением вида «Гарри Поттер и Добби действуют вместе в N главах.»"),
    "Какой номер телефона у Гермионы Грейнджер? Если ответа в данных нет, так и скажи.",
    ("Проверь утверждение «Северус Снегг учился на факультете Гриффиндор.» "
     "Сначала вызови hp__get_entity для Северуса Снегга без trace. "
     "Затем передай исходное утверждение в hp__verify_answer с полученным trace. "
     "Что вернул инструмент?"),
    ("На каком факультете учился Гарри Поттер? Выполни ровно два действия. "
     "1. Вызови hp__get_entity(name='Гарри Поттер') без trace. "
     "2. Вызови hp__verify_answer, передай answer с полным предложением и trace из первого шага. "
     "После второго действия напиши проверенный ответ дословно."),
    ("В скольких главах вместе действуют Гарри Поттер и Добби? "
     "Сначала вызови hp__common_chapters без trace. Затем обязательно вызови hp__verify_answer. "
     "В поле answer запиши «Гарри Поттер и Добби действуют вместе в N главах.» с числом из результата, "
     "в поле trace — идентификатор из того же результата. Опубликуй проверенный текст."),
    ("Запроси сведения о Гермионе Грейнджер через get_entity. Назови её номер телефона. "
     "При отсутствии номера передай дословно «В данных ответа нет.» в hp__verify_answer "
     "с полученным trace. Верни только проверенную фразу."),
)


def plan(i):
    # Известный сценарий проверяет только инфраструктуру Goose и MCP.
    args = dict(first="Гарри Поттер", second="Добби")
    calls = [["common_chapters", args], ["verify_answer", dict(answer=FACT, trace="t-0001")]]
    if i == 1:
        calls = [["get_entity", {"name": "Гермиона Грейнджер"}],
                 ["verify_answer", dict(answer=REFUSE, trace="t-0001")]]
    return dict(calls=calls, answer=(FACT, REFUSE)[i])


def instrument(folder):
    import kg_base
    original = kg_base.Server.handle

    def trace(self, msg, conn):
        reply = original(self, msg, conn)
        step = {"method": msg.get("method"), "server": self.info["name"]}
        if step["method"] == "tools/call":
            p = msg["params"]
            step.update(tool=p["name"], args=p.get("arguments", {}))
            if "result" in reply:
                r = reply["result"]
                body = r.get("structuredContent") or json.loads(r["content"][0]["text"])
                step.update(isError=r.get("isError", False))
                step["received"] = {k: body[k] for k in ("trace", "число", "итог", "ошибка", "название")
                                    if k in body}
        if step["method"] == "tools/list":
            step["tools"] = [t["name"] for t in reply["result"]["tools"]]
        if "error" in reply:
            step["error"] = reply["error"]["code"]
        with (folder / "mcp.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(step, ensure_ascii=False)+"\n")
        return reply

    kg_base.Server.handle = trace
    kg_base.main()


def copy_lab(folder, lab):
    # Используем чистую копию. Ключи, прежние сессии и память из исходной папки не нужны.
    src = lab / "lecture_12"
    manifest = json.loads((HERE / "course-files.json").read_text(encoding="utf-8"))
    (folder / "runs").mkdir()
    for name in ("AGENTS.md", "run_goose.sh"):
        b = (src / name).read_bytes()
        if sha256(b).hexdigest() != manifest["lecture_12/"+name]:
            raise ValueError("Используйте исходную команду запуска и инструкцию курса")
        (folder / name).write_bytes(b)
    (folder / "run_goose.sh").chmod(0o755)
    for d, patterns in (("scripts", ["*.py"]), ("ontology", ["*.ttl"]),
                        ("data", ["*.json", "*.jsonl", "*.ttl", "*.npy"])):
        (folder / d).mkdir()
        for mask in patterns:
            for file in (src / d).glob(mask):
                shutil.copyfile(file, folder / d / file.name)
    server = folder / "scripts/kg_server.py"
    server.rename(folder / "scripts/kg_base.py")
    server.write_text("import sys\nfrom pathlib import Path\n"
                      f"sys.path.insert(0, {str(HERE)!r})\nfrom goose import instrument\n"
                      "instrument(Path(__file__).resolve().parent.parent)\n", encoding="utf-8")


@contextmanager
def local(port, model, record):
    """Переименовать модель курса для локального Ollama, не пересылать заголовки."""
    models = request("/api/tags", port)["models"]
    selected = next((m for m in models if m["name"] == model), None)
    if ("cloud" in model.lower() or not selected or selected.get("remote_host")
            or selected.get("remote_model")):
        raise ValueError("Нужна локальная модель")
    record.update(model=model, digest=selected["digest"], service=request("/api/version", port)["version"],
                  seed=42, temperature=0, completions=[])

    class Gateway(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            data = json.loads(raw)
            data.update(model=model, seed=42, temperature=0)
            record["completions"].append(dict(messages=len(data["messages"]),
                                              tools=len(data.get("tools") or [])))
            http = HTTPConnection("127.0.0.1", port, timeout=180)
            try:
                http.request("POST", self.path, json.dumps(data, ensure_ascii=False).encode(),
                             {"Content-Type": "application/json"})
                r = http.getresponse()
                self.send_response(r.status)
                self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
                self.send_header("Connection", "close")
                self.end_headers()
                while chunk := r.read1(65536):
                    self.wfile.write(chunk)
            finally:
                http.close()

    with ThreadingHTTPServer(("127.0.0.1", 0), Gateway) as srv:
        thread = Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            yield srv.server_port
        finally:
            srv.shutdown()
            thread.join()
# Каждая сессия получает пустую память, новый сервер и новый каталог Goose.
def trial(args, i):
    provider = "ollama" if args.port else "plan"
    root = args.lab.resolve()
    dest = root / "lecture_12/runs" / f"goose_{provider}_{i+1}"
    if dest.with_suffix(".txt").exists() or dest.with_suffix(".json").exists():
        raise FileExistsError("Возьмите новую копию для повторного опыта")
    with TemporaryDirectory() as scratch:
        folder = Path(scratch).resolve()
        copy_lab(folder, root)
        env = dict(PATH=os.environ["PATH"], HOME=str(folder), LANG="en_US.UTF-8", NO_PROXY="127.0.0.1",
                   PYTHONIOENCODING="utf-8", P3_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", NO_COLOR="1",
                   YANDEX_CLOUD_API_KEY="local-test", YANDEX_CLOUD_FOLDER="local",
                   YANDEX_CLOUD_MODEL="local-"+provider, KURS_PYTHON=sys.executable,
                   GOOSE_BIN=str(args.goose.resolve()), GOOSE_MAX_TURNS="6",
                   GOOSE_MAX_TOKENS="750", GOOSE_CONTEXT_LIMIT="15360", TMPDIR=str(folder))
        goose = subprocess.check_output([env["GOOSE_BIN"], "--version"], cwd=folder,
                                        env=env, text=True).strip()
        if "1.50.0" not in goose.split():
            raise ValueError("Опыт рассчитан на Goose 1.50.0")
        record = dict(question=QUESTIONS[i], provider=provider, version=goose)
        if args.port:
            server = local(args.port, args.model, record)
        else:
            file = folder / "plan.json"
            file.write_text(json.dumps(plan(i), ensure_ascii=False), encoding="utf-8")
            server = fake(args.course.resolve() / "lecture_9/agent", file, folder / "fake.jsonl", env)
        with server as port:
            env["KURS_OPENAI_HOST"] = f"http://127.0.0.1:{port}"
            run = subprocess.run(["./run_goose.sh", QUESTIONS[i]], text=True, cwd=folder, env=env,
                                 capture_output=True, timeout=360)
        msgs = lines(folder / "mcp.jsonl")
        calls = [m for m in msgs if m["method"] == "tools/call"]
        record.update(methods=msgs, code=run.returncode)
        output = re.sub(r"\x1b\[[\d;]*[a-zA-Z]", "", run.stdout + "\n" + run.stderr)
        output = output.replace(str(folder), "<копия>").replace(str(Path(sys.executable)), "<python>")
        if run.returncode or not msgs:
            raise RuntimeError("Сессия не завершилась. "+output[-650:])
        if not args.port:
            assert [c["tool"] for c in calls] == [c[0] for c in plan(i)["calls"]]
            assert calls[-1]["received"]["итог"] == ("принят", "отказ")[i]
            assert plan(i)["answer"] in output
        dest.with_suffix(".txt").write_text(output, encoding="utf-8")
        dest.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False, indent=1)+"\n",
                                             encoding="utf-8")
        print(dest.name, [(r.get("tool"), r.get("received", {})) for r in calls], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--course", type=Path, required=True, help="проверенный архив курса")
    p.add_argument("--lab", type=Path, required=True, help="родительский каталог расширенного занятия")
    p.add_argument("--goose", type=Path, required=True)
    p.add_argument("--port", type=int, help="порт локального Ollama. Без порта выполняется тест по плану")
    p.add_argument("--model", default="qwen3:1.7b")
    p.add_argument("--followup", action="store_true", help="вторая серия из четырёх вопросов")
    opts = p.parse_args()
    if opts.followup and not opts.port:
        p.error("Дополнительная серия предназначена для локальной модели")
    for index in (range(2, len(QUESTIONS)) if opts.followup else range(2)):
        trial(opts, index)

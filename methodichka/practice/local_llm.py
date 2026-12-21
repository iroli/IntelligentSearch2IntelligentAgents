"""Воспроизводимый опыт с учебными текстами через Ollama только на этой машине."""
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
from time import perf_counter


def fingerprint(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def request(path, port, payload=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                         {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"У локального сервера код ответа {response.status}")
        return json.loads(response.read())
    finally:
        conn.close()


def add_model_options(parser):
    parser.add_argument("--port", default=11434, type=int, help="порт на 127.0.0.1")
    parser.add_argument("--model", default="qwen3:1.7b", help="имя установленной локальной модели")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--out", required=True, type=Path, help="новый файл протокола")


class Run:
    def __init__(self, options, task, source):
        self.port = options.port
        self.dest = options.out
        self.items = []
        self.options = {"temperature": 0, "seed": options.seed, "num_ctx": 8192}
        self.model = options.model
        if self.dest.exists():
            raise FileExistsError("Для нового запуска задайте свободное имя файла.")
        if "cloud" in self.model.lower():
            raise ValueError("Выберите локальную модель")
        models = request("/api/tags", self.port)["models"]
        record = next((r for r in models if r["name"] == self.model), None)
        if not record or record.get("remote_model") or record.get("remote_host"):
            raise ValueError("В списке локальных моделей не найдено подходящих весов")
        self.header = dict(task=task, inputs=fingerprint(source), model=self.model, options=self.options,
                           digest=record["digest"], think=False,
                           server=request("/api/version", self.port)["version"])
        with self.dest.open("x", encoding="utf-8") as f:
            f.write(json.dumps(self.header, ensure_ascii=False) + "\n")

    def ask(self, label, system, prompt, limit=400, schema=None):
        payload = dict(model=self.model, options=dict(self.options, num_predict=limit), think=False,
                       stream=False, messages=[{"role": "system", "content": system},
                                               {"role": "user", "content": prompt}])
        if schema is not None:
            payload["format"] = schema
        start = perf_counter()
        reply = request("/api/chat", self.port, payload)
        text = reply["message"]["content"]
        item = dict(key=label, request=fingerprint(payload), answer=text,
                    stop=reply.get("done_reason", ""), tokens_in=reply.get("prompt_eval_count", 0),
                    tokens_out=reply.get("eval_count", 0), seconds=round(perf_counter()-start, 3))
        self.items.append(item)
        with self.dest.open("a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(label, item["stop"], item["tokens_in"], item["tokens_out"], item["seconds"], flush=True)
        return text


def read_log(path):
    with Path(path).open(encoding="utf-8") as f:
        header = json.loads(next(f))
        records = [json.loads(row) for row in f]
    result = {r["key"]: r for r in records}
    if len(records) != len(result):
        raise ValueError("Повтор ключа в протоколе")
    return header, result

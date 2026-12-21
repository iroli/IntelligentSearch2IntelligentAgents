"""Глава 11. Повторить три опыта с локальной моделью или пройти по записи.
При повторном чтении вызываются все инструменты и проверяется каждый вход модели.
"""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

from agent_credit import CASES, exercise
from agent_tokens import ROOT
from local_llm import fingerprint, request


def connection(port, model):
    models = request("/api/tags", port)["models"]
    m = next((r for r in models if r["name"] == model), None)
    if not m or m.get("remote_host") or m.get("remote_model") or "cloud" in model.lower():
        raise ValueError("Нужна модель, установленная локально")
    return dict(server=request("/api/version", port)["version"], digest=m["digest"],
                params=dict(model=model, seed=42, temperature=0, max_tokens=600, reasoning_effort="none"))


class Turn:
    def __init__(self, params, *, port=None, stored=None):
        self.params = params
        self.port, self.stored = port, stored
        self.log = []

    def __call__(self, messages, tools):
        payload = dict(self.params, messages=messages)
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        key = fingerprint(payload)
        if self.port is None:
            row = self.stored[len(self.log)]
            if key != row["input"]:
                raise ValueError(f"Изменился вход шага {len(self.log)+1}")
        else:
            reply = request("/v1/chat/completions", self.port, payload)
            choice = reply["choices"][0]
            msg = {k: val for k, val in choice["message"].items() if k in ("role", "content", "tool_calls")}
            row = dict(input=key, message=msg, usage=reply["usage"], finish=choice["finish_reason"])
        self.log.append(row)
        if row["finish"] not in ("stop", "tool_calls"):
            return {"role": "incomplete"}
        return row["message"]


def study(*, path=ROOT/"credit-live.json", port=None, model="qwen3:1.7b", rdf=False):
    stored = None
    if port is None:
        stored = json.loads(path.read_text(encoding="utf-8"))
        data = stored["setup"]
    else:
        if path.exists():
            raise FileExistsError(path)
        data = connection(port, model)
    report = dict(setup=data, cases={})
    for k in CASES:
        turns = Turn(data["params"], port=port, stored=stored["cases"][k]["log"] if stored else None)
        trace = exercise(k, rdf, turns)
        report["cases"][k] = dict(log=turns.log, result=asdict(trace))
        print(k, trace.status, trace.steps, "шагов,", len(trace.observations), "вызовов,",
              sum(r["usage"]["prompt_tokens"] for r in turns.log), "токенов на входе")
    if stored is None:
        with path.open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
            f.write("\n")
    elif report != stored:
        raise ValueError("Проверка и исходная запись расходятся")
    return report


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--model", default="qwen3:1.7b")
    p.add_argument("--port", type=int, help="запрос к Ollama на 127.0.0.1")
    p.add_argument("--rdf", action="store_true")
    p.add_argument("--file", type=Path, help="для запроса к серверу укажите новый файл")
    a = p.parse_args()
    if a.port is not None and not a.file:
        p.error("укажите --file")
    study(path=a.file or ROOT/"credit-live.json", port=a.port, model=a.model, rdf=a.rdf)

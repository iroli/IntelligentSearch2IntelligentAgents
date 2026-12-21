"""Проверка двух агентов занятия 9. Для режима --live нужен установленный локально Ollama.
Укажите распакованный репозиторий курса, локальные веса BGE-M3 и новый каталог протоколов.
"""
from argparse import ArgumentParser
import contextlib
from functools import wraps
import io
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

from local_llm import request, fingerprint

DOMAINS = ("editor", "onegin")


def limit_calls(domain):
    """В опыте с моделью разрешаем только две формы запроса с одним ребром без загрузки внешних графов."""
    patterns = {
        "editor": re.compile(r"(?:SELECT \?d WHERE|ASK) \{ rv:[RST]\d\d rv:зависит_от \?d \.? *\}"),
        "onegin": re.compile(r"(?:SELECT \?d WHERE|ASK) \{ :\w+ :(?:секундант|няня|автор) \?d \.? *\}"),
    }

    def check(fn, is_query):
        @wraps(fn)
        def bounded(**kw):
            if is_query and not patterns[domain.DOMAIN].fullmatch(" ".join(kw.get("query", "").split())):
                return {"ошибка": "В опыте разрешена только учебная форма запроса с одним ребром"}
            for k in ["limit", "k"]:
                if k in kw and (type(kw[k]) is not int or not 1 <= kw[k] <= 20):
                    return {"ошибка": "Число документов должно быть целым, от 1 до 20"}
            return fn(**kw)
        return bounded
    domain.IMPL = {name: check(fn, name == "sparql_query") for name, fn in domain.IMPL.items()}


def run_one(ask, domain, llm, backend, question):
    start = perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        record = ask.run(question, domain, llm, backend, max_steps=12)
    record.pop("время")
    record["секунд всего"] = round(perf_counter()-start, 3)
    return record


def run_stubs(ask, domain, out):
    for i, (scenario, (question, plan, _)) in enumerate(domain.SCENARIOS.items(), 1):
        record = run_one(ask, domain.DOMAIN, ask.stub_llm(domain, scenario), "план", question)
        record["сценарий"] = scenario
        k = f"{domain.DOMAIN}-{i}"
        print(k, scenario, len(plan), record["проверка"]["итог"])
        save(out, k, record)


def save(out, name, value):
    with (out/(name+".json")).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=1)
        f.write("\n")


def server(a, llm):
    models = request("/api/tags", a.port)["models"]
    match = next((r for r in models if r["name"] == a.model), None)
    if not match or match.get("remote_model") or match.get("remote_host") or "cloud" in a.model:
        raise ValueError("Нужна локальная модель")
    host = f"http://127.0.0.1:{a.port}/v1"
    # У клиента только местный адрес. Ключи и настройки провайдеров из .env не загружаем.
    client = llm._client(host, "ollama")
    call = llm.make_llm(client, a.model)
    original = client.chat.completions.create
    manifest = dict(server=request("/api/version", a.port)["version"], digest=match["digest"],
                    model=a.model, temperature=0, max_tokens=1500, steps=12,
                    reasoning_effort="none", seed=42, transport="Chat Completions")
    log = []

    def traced(**kw):
        kw.update(reasoning_effort="none", seed=42)
        received = original(**kw)
        item = {"in": fingerprint(kw), "length": len(kw["messages"]),
                "stop": received.choices[0].finish_reason}
        if kw["messages"][-1].get("content") == llm.NUDGE:
            item["extra"] = kw["messages"][2:]
        log.append(item)
        return received

    client.chat.completions.create = traced
    return llm.tools_first(call), call, manifest, log


def study(a, ask, llm, dataset, domains):
    agent, bare, setup, calls = server(a, llm)
    setup["ограничение"] = "При прямом запросе SPARQL доступны только заданные формы с одним ребром"
    save(a.out, "conditions", setup)
    for dom in domains:
        limit_calls(dom)
        examples = [(it["id"], it["вопрос"]) for it in dataset.items(dom.DOMAIN)]
        for k, question in examples:
            calls.clear()
            record = run_one(ask, dom.DOMAIN, agent, a.model, question)
            record["запросы"] = list(calls)
            record["расход по шагам"] = list(llm.METER.calls)
            assert len(calls) == record["расход"]["вызовов модели"]
            print(k, len(calls), record["проверка"]["итог"], record["секунд всего"], flush=True)
            save(a.out, k, record)
        # Сравнение без документов, приглашения роли и описаний инструментов.
        question = dom.SCENARIOS["готовность" if dom.DOMAIN == "editor" else "ответ"][0]
        calls.clear()
        llm.METER.reset()
        messages = [{"role": "user", "content": question}]
        messages.append(bare(messages, []))
        save(a.out, "plain-"+dom.DOMAIN, dict(messages=messages, requests=calls, usage=llm.METER.calls))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--course", type=Path, required=True)
    p.add_argument("--bge", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--live", action="store_true", help="выполнить дополнительно два опыта по 16 вопросов")
    p.add_argument("--port", type=int, default=11434)
    p.add_argument("--model", default="qwen3:1.7b")
    a = p.parse_args()
    if a.out.exists():
        p.error("Выберите новый каталог, чтобы не заменить прошлый опыт")
    root = a.course.resolve()/"lecture_9"/"agent"
    if not (root/"data"/"p2_numbers.json").is_file():
        p.error("Нужен корень доверенной копии репозитория с материалами занятия 9")
    if not (a.bge/"model.safetensors").is_file():
        p.error("Нужен каталог BGE-M3 с model.safetensors")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                      LLM_TEMPERATURE="0", LLM_MAX_TOKENS="1500", LLM_TIMEOUT="300")
    sys.path.insert(0, str(root))
    import ask
    import llm_p2
    import eval_agent
    from verify import VERIFY_TOOL
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(2)
    embed = SentenceTransformer(str(a.bge.resolve()), device="cpu", local_files_only=True,
                                model_kwargs={"use_safetensors": True})
    modules = [ask.load_domain(d) for d in DOMAINS]
    a.out.mkdir(parents=True)
    for dom in modules:
        dom._bge[:] = [embed]
        save(a.out, dom.DOMAIN+"-tools", dom.TOOLS+[VERIFY_TOOL])
        run_stubs(ask, dom, a.out)
    if a.live:
        study(a, ask, llm_p2, eval_agent, modules)


if __name__ == "__main__":
    main()

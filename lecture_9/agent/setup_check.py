#!/usr/bin/env python3
"""Проверка машины перед практикумом 2. Ничего не устанавливает и не меняет.

    python3 setup_check.py           пакеты, Java, данные, кэш BGE-M3, ключ в .env, Goose, сервер MCP
    python3 setup_check.py --live    плюс два запроса к модели: список моделей и пробный вызов функции

Пробный вызов стоит несколько сотен токенов. Он показывает главное перед работой: ключ принят, каталог верный,
выбранная модель вызывает функции в OpenAI-совместимом API.
"""
import importlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import llm_p2  # noqa: E402

DATA = ["corpus_Aprime_standards.csv", "reviews.csv", "review.owl", "shapes.ttl", "emb_reg_bgem3.npy", "queries_Aprime.csv",
        "onegin_stanzas.csv", "onegin_relations.ttl", "onegin_text.ttl", "emb_bgem3.npy", "qa_onegin.csv"]


def line(ok, text):
    print(("  да   " if ok else "  НЕТ  ") + text)
    return ok


def packages():
    print("Пакеты Python", sys.version.split()[0])
    for name in ("numpy", "rdflib", "pyshacl", "owlready2", "networkx", "openai", "nltk", "sentence_transformers", "nbformat"):
        try:
            m = importlib.import_module(name)
            line(True, f"{name} {getattr(m, '__version__', '')}")
        except Exception as e:
            line(False, f"{name}: {type(e).__name__}")


def files():
    print("Данные и модели")
    for f in DATA:
        line((HERE / "data" / f).exists(), f"data/{f}")
    line(shutil.which("java") is not None, "Java для машины вывода Pellet")
    cache = pathlib.Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-m3"
    line(cache.exists(), "BGE-M3 в кэше Hugging Face (нужна поиску по смыслу на новых запросах)")


def goose():
    print("Goose и сервер MCP")
    cands = [os.environ.get("GOOSE_BIN"), HERE / ".tools" / "goose", HERE.parent.parent / "goose-tutorial" / ".tools" / "goose",
             HERE.parent.parent / "ai4science-razbor" / "build" / ".tools" / "goose", shutil.which("goose")]
    g = next((str(c) for c in cands if c and pathlib.Path(c).exists()), None)
    if line(g is not None, f"Goose: {g or 'нет, запустите ./install_goose.sh'}") and g:
        v = subprocess.run([g, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                           env=dict(os.environ, GOOSE_PATH_ROOT=str(HERE / ".goose"))).stdout.strip()
        print("       версия", v)
    from mcp_probe import StdioClient
    t0 = time.time()
    try:
        c = StdioClient([sys.executable, str(HERE / "mcp_server.py")], show=False)
        n = len(c.request("tools/list")["result"]["tools"])
        c.close()
        line(n == 10, f"сервер MCP отвечает: {n} инструментов за {time.time() - t0:.1f} с")
    except Exception as e:
        line(False, f"сервер MCP: {type(e).__name__}: {e}")


def model(live):
    print("Модель")
    st = llm_p2.status()
    for k, v in st.items():
        print(f"       {k}: {v}")
    key, folder, name, uri, base = llm_p2.yandex_settings()
    if not (key and folder):
        line(False, "ключа и каталога Яндекса в .env нет: работа пойдёт по записям, см. .env.example")
        return
    if not live:
        print("       запрос к модели не отправлялся: python3 setup_check.py --live")
        return
    client = llm_p2._client(base, key, project=folder)
    try:
        ids = [m.id for m in client.models.list().data]
        line(True, f"ключ принят, моделей в списке: {len(ids)}")
        print("       ", ", ".join(ids[:12]))
    except Exception as e:
        line(False, f"список моделей: {type(e).__name__}: {str(e)[:200]}")
    tool = {"type": "function", "function": {"name": "get_record", "description": "Полный текст записи положения по номеру.",
                                             "parameters": {"type": "object", "properties": {"record_id": {"type": "string"}},
                                                            "required": ["record_id"]}}}
    t0 = time.time()
    try:
        r = client.chat.completions.create(model=uri, max_tokens=300, temperature=0, tools=[tool], tool_choice="auto",
                                           messages=[{"role": "user", "content": "Вызови get_record для записи R66."}])
        m = r.choices[0].message
        calls = [(tc.function.name, tc.function.arguments) for tc in (m.tool_calls or [])]
        line(bool(calls), f"{name} вызывает функции: {calls or m.content!r} за {time.time() - t0:.1f} с, "
                          f"токенов {getattr(r.usage, 'total_tokens', '?')}")
    except Exception as e:
        line(False, f"пробный вызов {name}: {type(e).__name__}: {str(e)[:300]}")


if __name__ == "__main__":
    packages()
    files()
    goose()
    model("--live" in sys.argv)

"""Проверка журналов и повторение шести опытов из занятия 12 только по сохранённым ответам."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

os.environ.update(P3_OFFLINE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                  YANDEX_CLOUD_MODEL="yandexgpt-5.1")


def local_models(s, x, bge, cross):
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    torch.set_num_threads(3)
    state = s._load()
    ids = json.loads((s.DATA / "emb_ids.json").read_text(encoding="utf-8"))
    matrix = np.load(s.DATA / "emb_bge_m3.npy", allow_pickle=False).astype("float32")
    assert matrix.shape == (5926, 1024) and set(ids) == set(state["by_pid"])
    model = SentenceTransformer(str(bge.resolve(strict=True)), local_files_only=True, device="cpu",
                                model_kwargs={"use_safetensors": True})
    state["model"] = model, matrix, ids
    x._cache["cross"] = CrossEncoder(str(cross.resolve(strict=True)), device="cpu",
                                    local_files_only=True, max_length=512,
                                    automodel_args={"use_safetensors": True})
    assert s._model() and x._cross()
    s.vector = lru_cache(1024)(s.vector)
    s.ranked = lru_cache(2048)(s.ranked)


def load(file):
    return json.loads(file.read_text(encoding="utf-8"))


def ledger(data):
    calls = [json.loads(x) for x in (data / "llm_log.jsonl").read_text(encoding="utf-8").splitlines()]
    cache = load(data / "llm_cache.json")
    record = load(data / "llm_numbers.json")
    assert len(calls) == len(cache) == len(set(c["ключ"] for c in calls)) == 62
    counter = Counter(c["этап"] for c in calls)
    for row in calls:
        value = cache[row["ключ"]]
        for key in ("этап", "токенов_запроса", "токенов_ответа", "секунд"):
            assert row[key] == value[key]
        assert value["сообщение"]["content"].strip()
    for name, n in counter.items():
        line = record["расход"]["по_этапам"][name]
        assert line["вызовов"] == n
        for key in ("токенов_запроса", "токенов_ответа"):
            assert sum(c[key] for c in calls if c["этап"] == name) == line[key]
    tokens = [sum(c[k] for c in calls) for k in ("токенов_запроса", "токенов_ответа")]
    assert tokens == [20893, 2733]
    print("Вызовы по журналу", dict(counter), "запросы и ответы", tokens, "всего", sum(tokens))
    return record


def replay(root, bge, cross):
    record = ledger(root / "data")
    if not bge and not cross:
        return
    if not bge or not cross:
        raise ValueError("Нужны обе модели")
    sys.path.insert(0, str(root / "scripts"))
    import hp_llm as h
    import hp_extras as x
    local_models(h.S, x, bge, cross)
    checks = [("извлечение", h.llm_extract), ("сводки", h.llm_summaries),
              ("судья", h.llm_judge), ("переранжирование", h.llm_rerank),
              ("память", h.llm_memory_summary)]
    failed = []
    keys = Counter()
    chat = h.L.chat

    def counted(messages, stage, tools=None, max_tokens=600, temperature=0.0):
        key = h.L.key_of(messages, tools, max_tokens, temperature)
        keys[key] += 1
        return chat(messages, stage, tools, max_tokens, temperature)

    h.L.chat = counted
    for name, function in checks:
        try:
            v = function()
            if v != record[name]:
                print(name, "расходятся поля", [k for k in v if v[k] != record[name].get(k)])
                failed.append(name)
            else:
                print(name, "совпало")
        except RuntimeError as e:
            failed.append(name)
            print(name, str(e))
    assert all(c["из_кэша"] for c in h.L.METER.calls)
    print("Чтений", sum(keys.values()), "различных запросов", len(keys),
          "найдено ключей", len(keys.keys() & h.L._cache.keys()))
    if failed or set(keys) != set(h.L._cache):
        raise ValueError("Не совпали опыты. Проверьте версию курса, выборку, модели и PYTHONHASHSEED")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--course", type=Path, required=True)
    p.add_argument("--bge", type=Path)
    p.add_argument("--cross", type=Path)
    a = p.parse_args()
    replay(a.course.resolve() / "lecture_12", a.bge, a.cross)

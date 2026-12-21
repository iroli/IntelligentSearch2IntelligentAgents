"""Глава 13. Повтор поиска по архиву и подсчёт окон по данным двух занятий.
Нужны доверенная копия репозитория курса и местная копия MiniLM.
"""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys


def compare(archive, model):
    import check_practicum as cp
    import memory_agent as ma
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(2)
    store = ma.MemoryStore()
    for i, (t, s) in enumerate(cp.RECORDS, 1):
        source = dict(сессия=1, ход=i, кто="приложение" if t == "эпизод" else "пользователь")
        store.save(t, s, source, 4)
    store._vec["m"] = SentenceTransformer(str(model.resolve()), local_files_only=True, device="cpu",
                                         model_kwargs={"use_safetensors": True})
    docs = [v["текст"] for v in store.records]
    data = []
    for q, want in cp.SEARCH_KEY:
        vector = store._vectors(q, docs)
        raw = store._bm25(q, docs)
        choices = [[r["id"] for r in store.search(q, 5, mode=kind)] for kind in ("слова", "векторы")]
        print(q, "ключ", want, "слова", choices[0][0], "векторы", choices[1][0])
        data.append(dict(query=q, want=want, words=raw, cosine=vector, order=choices))
    archive["records"] = store.records
    archive["queries"] = data
    archive["editor"] = {}
    for k, function, ids in [("article_reviews", ma.te.article_reviews, [f"P{i}" for i in range(1, 9)]),
                             ("get_record", ma.te.get_record, [r["id"] for r in ma.te.ROWS])]:
        archive["editor"][k] = {i: function(i) for i in ids}
    archive["editor"]["ready_articles"] = ma.te.ready_articles()
    archive["editor"]["validate_data"] = ma.te.validate_data()


def windows(archive):
    import hp_memory as m
    stream = m.scripted_session()
    counts = {}
    for row in m.compare_strategies():
        mode = row["стратегия"]
        per_prefix = [sum(m.tokens(text) for _, text in m.view(stream, j, mode)) for j in range(1, 24)]
        assert sum(per_prefix) == row["токенов_за_сессию"]
        # Вход после первого условия и после каждого очередного результата.
        ends = per_prefix[::2]
        print(mode, "все префиксы", sum(per_prefix), "12 состояний", sum(ends),
              "конец", ends[-1], row["условие_в_окне_в_конце"])
        counts[mode] = dict(sizes=per_prefix, keeps=row["условие_в_окне_в_конце"])
    arch = m.memgpt_demo()
    print(arch)
    assert arch["найден_в_архиве"] and "Когтевран" in arch["найден_в_архиве"][0]
    assert not arch["факт_1_го_хода_в_окне"] and arch["закреплённое_в_окне"]
    archive.update(counts=counts, retrieval=arch)
    lib = m.LongTermMemory(now=lambda: 100)
    before = lib.write("Северус Снегг", kind="предпочтение", key="любимый персонаж")
    after = lib.write("Полумна Лавгуд", kind="предпочтение", key="любимый персонаж")
    assert before["записано"] and after["заменило"] == before["запись"]
    again = lib.write("Полумна Лавгуд", kind="предпочтение", key="любимый персонаж")
    assert not again["записано"] and again["запись"] == after["запись"]
    assert [r["действует"] for r in lib.records] == [False, True]
    assert not lib.write("Сириус", kind="предпочтение", source="инструмент")["записано"]
    code = "прочитать карточку и проверить"
    assert not lib.write(code, kind="навык", source="пользователь")["записано"]
    assert lib.write(code, kind="навык", source="проверенный ответ", key="навык:карточка")["записано"]
    try:
        lib.skill("карточка")
    except json.JSONDecodeError:
        print("Принятый текст не читается как навык.")
    else:
        raise AssertionError("Изменился формат навыка")
    from memory_lab import accept_skill
    steps = ["hp__get_entity(X)", "hp__get_entity(родитель[0])",
             "hp__get_entity(родитель[1])", "hp__verify_answer"]
    raw = json.dumps(steps)
    assert accept_skill(raw, verified=True, expected=steps) == tuple(steps)
    assert lib.write(raw, kind="навык", source="проверенный ответ", key="навык:карточка")["записано"]
    assert lib.skill("карточка") == steps
    print("Замена, повтор, два отказа и чтение четырёх шагов проверены.")


def measure(root, model):
    os.environ.update(HF_HUB_OFFLINE="1", L10_OFFLINE="1", P3_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    root = root.resolve()
    sys.path.insert(0, str(root/"lecture_10/scripts"))
    archive = {}
    compare(archive, model)
    sys.path.insert(0, str(root/"lecture_12/scripts"))
    # В двух занятиях есть файлы с одним и тем же импортируемым именем.
    sys.modules.pop("search_bm25", None)
    windows(archive)
    return archive


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--course", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True, help="paraphrase-multilingual-MiniLM-L12-v2")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    data = measure(a.course, a.model)
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
            f.write("\n")

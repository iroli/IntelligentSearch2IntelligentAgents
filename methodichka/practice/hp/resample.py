"""Проверка чувствительности к повторному отбору шести исходных групп без изменения файлов курса."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

os.environ.update(HF_HUB_OFFLINE="1", P3_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


def resample(course, bge):
    sys.path.insert(0, str(course.resolve() / "lecture_12/scripts"))
    import hp_search as s
    import eval_search as ev
    old = ev.DATA
    saved = [json.loads(x) for x in (old / "eval_questions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(saved) == 184
    with TemporaryDirectory() as folder:
        ev.DATA = Path(folder)
        try:
            again = ev.resample_original(seed=11)
        finally:
            ev.DATA = old
    original = saved[:170]
    assert Counter(q["template"] for q in again) == Counter(q["template"] for q in original)
    unique = lambda rows: {q["question"] for q in rows}
    print("Совпало строк", sum(a == b for a, b in zip(again, original)), "из", len(original))
    print("Ушло вопросов", len(unique(original) - unique(again)),
          "добавилось", len(unique(again) - unique(original)))
    if bge is None:
        return
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(3)
    ids = json.loads((s.DATA / "emb_ids.json").read_text(encoding="utf-8"))
    x = np.load(s.DATA / "emb_bge_m3.npy", allow_pickle=False).astype("float32")
    model = SentenceTransformer(str(bge.resolve(strict=True)), device="cpu", local_files_only=True,
                                model_kwargs={"use_safetensors": True})
    s._load()["model"] = model, x, ids

    @lru_cache(None)
    def ranked(query):
        return {c: ev.rank(query, c, 50) for c in ("words", "graph", "vector")}

    # Проверяем влияние буквального повторения формулировки главы («преподавал» для всех).
    literal = [dict(q, question=q["question"].replace("преподавала", "преподавал"))
               for q in saved[170:]]
    for label, sample in [("Исходные", saved), ("Повторный отбор", again+saved[170:]),
                          ("Без согласования", original+literal),
                          ("Повторный отбор без согласования", again+literal)]:
        for k, d in [(60, 50), (10, 50), (60, 20)]:
            rows = [ev.metrics(s.rrf(ranked(q["question"]), k, d)[:10], q["gold"]) for q in sample]
            print(label, k, d, "Hits@5, nDCG@10", *(round(sum(r[p] for r in rows)/len(rows), 4)
                                                   for p in ("R@5", "nDCG@10")))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--course", required=True, type=Path)
    p.add_argument("--bge", type=Path, help="для нового прогона гибрида")
    resample(**vars(p.parse_args()))

"""Векторы фрагментов корпуса моделью BAAI/bge-m3 (лекция 6). Считаются один раз и сохраняются в data/.

Выход: data/emb_bge_m3.npy (float16, нормированные), data/emb_ids.json (порядок фрагментов).
Промежуточные результаты пишутся каждые 256 фрагментов, повторный запуск продолжает с места остановки.
Запуск: HF_HUB_OFFLINE=1 python3 scripts/embed.py
"""
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODEL = "BAAI/bge-m3"
STEP = 256


def passage_text(p):
    return f"{p['title']}. {p['section']}. {p['text']}"


def main():
    from sentence_transformers import SentenceTransformer
    passages = [json.loads(line) for line in open(DATA / "passages.jsonl", encoding="utf-8")]
    ids = [p["id"] for p in passages]
    part = DATA / "_emb_part.npy"
    done = np.load(part) if part.exists() else np.zeros((0, 1024), dtype=np.float16)
    model = SentenceTransformer(MODEL, device="cpu")
    model.max_seq_length = 512
    for start in range(len(done), len(passages), STEP):
        batch = [passage_text(p) for p in passages[start:start + STEP]]
        x = model.encode(batch, batch_size=16, normalize_embeddings=True).astype(np.float16)
        done = np.vstack([done, x])
        np.save(part, done)
        print(f"{len(done)} из {len(passages)}", flush=True)
    np.save(DATA / "emb_bge_m3.npy", done)
    (DATA / "emb_ids.json").write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
    part.unlink(missing_ok=True)
    print("готово:", done.shape)


if __name__ == "__main__":
    main()

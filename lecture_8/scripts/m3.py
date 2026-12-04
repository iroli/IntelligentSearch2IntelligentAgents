#!/usr/bin/env python3
"""Три представления текста одной моделью BGE-M3: плотный вектор, веса слов и векторы токенов.

BGE-M3 [Chen и др. 2024] прогоняет текст через кодировщик XLM-RoBERTa один раз и получает три представления:
  плотный вектор   скрытое состояние первого токена [CLS], нормированное, 1024 числа;
  веса слов        relu(w·h_t) для каждого токена (головка sparse_linear.pt), у повторного токена берётся наибольший вес;
  векторы токенов  W·h_t для каждого токена, кроме первого, нормированные (головка colbert_linear.pt), как в ColBERT.
Оценки пары запрос q и документ d:
  плотная      скалярное произведение плотных векторов;
  по словам    сумма произведений весов токенов, общих для q и d;
  по токенам   для каждого токена q лучший токен d по скалярному произведению, среднее по токенам q (MaxSim).
Код повторяет BGEM3FlagModel из пакета FlagEmbedding без этого пакета: transformers и две головки из кэша Hugging Face.
Плотный вектор сверяется с векторами лекций 6 и 7, которые считал sentence-transformers.

Запуск: python3 scripts/m3.py encode
Результат: data/m3_sparse.json (веса слов), data/cache/m3_colbert_<набор>.npz (векторы токенов, в git не идут),
data/m3_numbers.json (время, размеры, сверка плотных векторов).
"""
import csv, json, os, pathlib, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
CACHE = DATA / "cache"
NAME = "BAAI/bge-m3"
EXTRA_ONEGIN = ["Что привело к гибели Ленского", "Почему Онегин стрелялся с Ленским",
                "О каких сюжетных линиях рассказывает роман"]


def read(name):
    return list(csv.DictReader(open(DATA / name, encoding="utf-8")))


def texts_of(kind):
    """Тексты наборов в том виде, в каком их кодировали лекции 6 и 7."""
    if kind == "stanzas":
        return [r["текст"].replace(" / ", "\n") for r in read("onegin_stanzas.csv")]
    if kind == "onegin_q":
        return [q["запрос"] for q in read("queries_onegin.csv")] + EXTRA_ONEGIN
    if kind == "qa_q":
        return [q["вопрос"] for q in read("qa_onegin.csv")]
    if kind == "records":
        return [r["название"] + ". " + r["формулировка"] for r in read("corpus_Aprime_standards.csv")]
    if kind == "reg_q":
        return [q["запрос"] for q in read("queries_Aprime.csv")]
    raise KeyError(kind)


STORED = {"stanzas": "emb_bgem3.npy", "onegin_q": "emb_onegin_q_bgem3.npy", "qa_q": "emb_qa_bgem3.npy",
          "records": "emb_reg_bgem3.npy", "reg_q": "emb_reg_q_bgem3.npy"}


class M3:
    """Кодировщик BGE-M3 с тремя головками на процессоре."""

    def __init__(self):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(NAME)
        self.model = AutoModel.from_pretrained(NAME, torch_dtype=torch.float32).eval()
        h = self.model.config.hidden_size
        self.colbert = torch.nn.Linear(h, h)
        self.sparse = torch.nn.Linear(h, 1)
        for lin, fname in ((self.colbert, "colbert_linear.pt"), (self.sparse, "sparse_linear.pt")):
            sd = torch.load(hf_hub_download(NAME, fname, local_files_only=True), map_location="cpu")
            lin.load_state_dict({k: v.float() for k, v in sd.items()})
            lin.eval()
        self.unused = {self.tok.cls_token_id, self.tok.eos_token_id, self.tok.pad_token_id, self.tok.unk_token_id}

    def encode(self, texts, batch_size=8, max_length=8192):
        torch = self.torch
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        out = [None] * len(texts)
        with torch.no_grad():
            for b in range(0, len(order), batch_size):
                idx = order[b:b + batch_size]
                enc = self.tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_length,
                               return_tensors="pt")
                hs = self.model(**enc).last_hidden_state
                dense = torch.nn.functional.normalize(hs[:, 0], dim=-1)
                weights = torch.relu(self.sparse(hs)).squeeze(-1)
                colb = self.colbert(hs[:, 1:]) * enc["attention_mask"][:, 1:, None].float()
                colb = torch.nn.functional.normalize(colb, dim=-1)
                for j, i in enumerate(idx):
                    n = int(enc["attention_mask"][j].sum())
                    ids = enc["input_ids"][j, :n].tolist()
                    lw = {}
                    for t, w in zip(ids, weights[j, :n].tolist()):
                        if t not in self.unused and w > 0 and w > lw.get(t, 0.0):
                            lw[t] = w
                    out[i] = {"dense": dense[j].numpy().astype(np.float32), "sparse": lw,
                              "colbert": colb[j, :n - 1].numpy().astype(np.float16), "tokens": n}
        return out


# ---------------------------------------------------------------- оценки пары
def sparse_score(q, d):
    """q, d: словари {токен: вес}. Сумма произведений весов общих токенов."""
    return float(sum(w * d[t] for t, w in q.items() if t in d))


def colbert_score(q, d):
    """q: векторы токенов запроса (m×1024), d: документа (n×1024). Среднее по токенам запроса лучших произведений."""
    s = q.astype(np.float32) @ d.astype(np.float32).T
    return float(s.max(axis=1).mean())


def save_colbert(kind, items):
    CACHE.mkdir(parents=True, exist_ok=True)
    lens = np.array([it["colbert"].shape[0] for it in items])
    np.savez(CACHE / f"m3_colbert_{kind}.npz", vecs=np.concatenate([it["colbert"] for it in items]),
             offsets=np.concatenate([[0], np.cumsum(lens)]))


def load_colbert(kind):
    z = np.load(CACHE / f"m3_colbert_{kind}.npz")
    v, off = z["vecs"], z["offsets"]
    return [v[off[i]:off[i + 1]] for i in range(len(off) - 1)]


def load_sparse():
    """Веса слов всех наборов: {набор: [{токен(int): вес}]}."""
    d = json.load(open(DATA / "m3_sparse.json", encoding="utf-8"))
    return {k: [{int(t): w for t, w in item.items()} for item in v] for k, v in d["weights"].items()}


def encode_all():
    t0 = time.time()
    m = M3()
    numbers = {"модель": NAME, "загрузка_с": round(time.time() - t0, 1), "наборы": {}}
    sparse, tokens_text = {}, {}
    for kind in STORED:
        texts = texts_of(kind)
        t0 = time.time()
        items = m.encode(texts)
        dt = time.time() - t0
        stored = np.load(DATA / STORED[kind]).astype(np.float32)
        mine = np.stack([it["dense"] for it in items])
        cos = (mine * stored[:len(mine)]).sum(axis=1)
        save_colbert(kind, items)
        sparse[kind] = [{str(t): round(w, 4) for t, w in it["sparse"].items()} for it in items]
        n_tok = [it["tokens"] for it in items]
        n_sparse = [len(it["sparse"]) for it in items]
        numbers["наборы"][kind] = {
            "текстов": len(texts), "секунд": round(dt, 1), "токенов_всего": int(sum(n_tok)),
            "токенов_медиана": int(np.median(n_tok)), "весов_слов_в_среднем": round(float(np.mean(n_sparse)), 1),
            "байт_плотные_float32": int(mine.size * 4),
            "байт_веса_слов": int(sum(n_sparse) * 8),
            "байт_векторы_токенов_float16": int(sum(it["colbert"].size for it in items) * 2),
            "сверка_плотных": {"косинус_мин": round(float(cos.min()), 6), "косинус_среднее": round(float(cos.mean()), 6)}}
        print(kind, numbers["наборы"][kind], flush=True)
        if kind in ("onegin_q", "qa_q", "reg_q"):
            tokens_text[kind] = [{m.tok.convert_ids_to_tokens(t): round(w, 3)
                                  for t, w in sorted(it["sparse"].items(), key=lambda x: -x[1])} for it in items]
    json.dump({"weights": sparse}, open(DATA / "m3_sparse.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(tokens_text, open(DATA / "m3_query_words.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(numbers, open(DATA / "m3_numbers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[1:] == ["encode"]:
        encode_all()
    else:
        print(__doc__)

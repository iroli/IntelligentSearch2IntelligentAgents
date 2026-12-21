"""Оценить пары вопроса и документа локальным перекрёстным кодировщиком.
Упорядочение выполняется в пределах каждого списка из 20 документов.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

from fusion import DATASETS, dataset, pools, position, read, report
from retrieval import load


def rerank(pool, values):
    return sorted(pool, key=lambda d: -values[d])


class Pairs:
    def __init__(self, folder, batch=8, double=False):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        if not folder.is_dir() or batch < 1:
            raise ValueError("Проверьте путь к модели и размер пакета")
        torch.set_num_threads(3)
        self.batch = batch
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, use_safetensors=True).eval()

        if double:
            self.model.double()

    def predict(self, question, texts):
        import torch
        pairs = [(question, text) for text in texts]
        result = [None]*len(pairs)
        order = sorted(range(len(pairs)), key=lambda i: -len(pairs[i][1]))
        with torch.inference_mode():
            for i in range(0, len(order), self.batch):
                group = order[i:i+self.batch]
                ids = self.tok([pairs[j] for j in group], return_tensors="pt",
                               padding=True, truncation=True, max_length=512)
                out = self.model(**ids).logits
                if out.shape != (len(group), 1):
                    raise ValueError("Модель должна выдавать одно число на пару")
                if not torch.isfinite(out).all():
                    raise ArithmeticError("Получен NaN или бесконечность. Повторите с --double.")
                for j, x in zip(group, out[:, 0].tolist()):
                    result[j] = x
        return result


def run(model, name, kind):
    docs, questions, runs = dataset(name)
    scores = {}
    ranges = {q: pools(runs, q) for q in questions}
    start = perf_counter()
    for q, (question, _) in questions.items():
        # Каждый документ из объединения нескольких списков обрабатываем один раз.
        selected = list(dict.fromkeys(d for lst in ranges[q].values() for d in lst))
        values = model.predict(question, [docs[d] for d in selected])
        scores[q] = dict(zip(selected, values))
    print(name, sum(map(len, scores.values())), "пар за", round(perf_counter()-start, 2), "с")
    reference = read("rerank_numbers.json")[name]["пулы"]
    for label, results in reference.items():
        orders = {q: rerank(group[label], scores[q]) for q, group in ranges.items()}
        expected = results["переранжирование"][kind]
        target = expected["NDCG@10"], expected["R@3"]
        print(label, report(questions, orders, 3), "в записи", target)
        if label == "BGE-M3" and name == "qa":
            for q in ("a11", "a15"):
                rel = questions[q][1]
                print(q, position(ranges[q][label], rel), "→", position(orders[q], rel))
    return scores


def own(model, folder, positions):
    docs, questions, _ = load(folder=folder)
    texts = {d: row["название"]+". "+row["формулировка"] for d, row in docs.items()}
    first = json.loads(positions.read_text(encoding="utf-8"))
    if set(first) != set(questions):
        raise ValueError("Нужен один список кандидатов на каждый вопрос")
    pool, second, scores = {}, {}, {}
    for q, (question, grades) in questions.items():
        cand = first[q][:20]
        if not cand or len(set(cand)) != len(cand) or not set(cand) <= texts.keys():
            raise ValueError(f"Проверьте список отобранных документов {q}")
        pool[q] = cand
        values = model.predict(question, [texts[d] for d in cand])
        scores[q] = dict(zip(cand, values))
        second[q] = rerank(cand, scores[q])
        print(q, position(cand, grades), "→", position(second[q], grades), second[q][:3])
    print("R@20", report(questions, pool, 20)[1])
    print("nDCG@10 и R@3", report(questions, pool, 3), "→", report(questions, second, 3))
    return {"scores": scores, "ranked": second}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--kind", choices=("mMiniLM", "MiniLM-англ"), default="mMiniLM")
    p.add_argument("--out", type=Path, help="новый файл оценок")
    p.add_argument("--kg", type=Path, help="папка проекта с corpus.csv и queries.csv")
    p.add_argument("--candidates", type=Path, help="JSON, списки id по каждому вопросу")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--double", action="store_true", help="вычисления с двойной точностью")
    a = p.parse_args()
    if bool(a.kg) != bool(a.candidates):
        p.error("Укажите вместе --kg и --candidates")
    if a.out and a.out.exists():
        p.error("Файл уже существует")
    double = a.double or a.kind == "MiniLM-англ"
    model = Pairs(a.model, a.batch, double)
    if not a.kg:
        question = dataset("qa")[1]["a04"][0]
        pieces = model.tok.tokenize(question)
        print(len(pieces), "частей", pieces)
        data = {name: run(model, name, a.kind) for name in DATASETS}
        result = dict(kind=a.kind, double=double, tokens=pieces, scores=data)
    else:
        result = own(model, a.kg, a.candidates)
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()

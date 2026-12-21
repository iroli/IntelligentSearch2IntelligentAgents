"""Повтор двух способов подсчёта токенов, сравнение четырёх форм вопроса о сроке."""
from argparse import ArgumentParser
import json
from pathlib import Path

from retrieval import DATA, Index, analyse, load

ROOT = DATA / "agents"
REPHRASED = ("Сколько недель даётся на подготовку отзыва",
             "Сколько недель даётся рецензенту на подготовку отзыва?",
             "срок подготовки отзыва рецензентом", "срок подготовки отзыва")


def read(name, folder=ROOT):
    return json.loads((folder/(name+".json")).read_text(encoding="utf-8"))


def message_text(item):
    """Запись, по которой считали длины в § 10.4. Разметку ролей добавляет шаблон."""
    if item.get("tool_calls"):
        return json.dumps(item["tool_calls"], ensure_ascii=False)
    return item["content"]


def observe(root, tokenizer):
    def length(s):
        if not isinstance(s, str):
            s = json.dumps(s, ensure_ascii=False)
        return len(tokenizer.encode(s, add_special_tokens=False))
    results = {}
    for domain in ("editor", "onegin"):
        docs = read(domain+"-tools", root)
        r = {"tools": length(docs), "runs": {}}
        for file in sorted(root.glob(domain+"-[1-9].json")):
            data = read(file.stem, root)
            state = data["messages"]
            components, estimate, template = [], [], []
            r["system"] = length(state[0]["content"])
            for pos, item in enumerate(state):
                if item["role"] == "assistant":
                    estimate.append(r["tools"] + sum(components))
                    template.append(len(tokenizer.apply_chat_template(state[:pos], tools=docs,
                                                  add_generation_prompt=True)))
                components.append(length(message_text(item)))
            r["runs"][file.stem] = dict(estimate=estimate, template=template, components=components)
            print(domain, data["сценарий"], estimate, sum(estimate), template, sum(template))
        results[domain] = r
    return results


def phrase_scores(model):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(2)
    encoder = SentenceTransformer(str(model.resolve()), device="cpu", local_files_only=True,
                                  model_kwargs={"use_safetensors": True})
    docs, questions, w = load()
    assert REPHRASED[0] == questions["q05"][0]
    engine = Index(docs, w)
    queries = encoder.encode(list(REPHRASED), normalize_embeddings=True)
    from vectors import corpus
    vectors, _ = corpus("review")
    index = np.array([vectors[d] for d in docs], dtype=np.float32)
    out = []
    for text, v in zip(REPHRASED, queries):
        scores = index @ v
        assert list(docs)[int(scores.argmax())] == "R66"
        order = [d for d, _ in engine.search(text, k=len(docs))]
        shared = sorted(set(analyse(text)) & set(analyse(" ".join(docs["R66"].values()))))
        record = dict(query=text, words=order, shared=shared, first="R66", cosine=round(float(scores.max()), 3))
        print(record)
        out.append(record)
    return out


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", type=Path, required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bge", type=Path, help="каталог BGE-M3 для опыта с формулировками")
    mode.add_argument("--counts-only", action="store_true",
                      help="оба подсчёта длины для всех протоколов, без поиска по векторам")
    ap.add_argument("--records", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.out and a.out.exists():
        ap.error("Укажите новый файл")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(a.tokenizer.resolve()), local_files_only=True)
    result = observe(a.records, tok)
    if not a.counts_only:
        result["search"] = phrase_scores(a.bge)
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
            f.write("\n")
    else:
        reference = read("tokens")
        if a.counts_only:
            del reference["search"]
        if result != reference:
            raise ValueError("Измерения расходятся с данными главы 10")
        print("Все измерения совпали с сохранёнными.")

"""Семь каналов на 170 или 184 вопросах. Измерения только с локальными моделями."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

from replay import local_models


def measure(course, bge, cross, build, out):
    root = course.resolve() / "lecture_12"
    sys.path.insert(0, str(root / "scripts"))
    import hp_search as s
    import hp_more as m
    import hp_extras as x
    import hp_agent as agent
    import eval_search as ev
    local_models(s, x, bge, cross)
    st = s._load()
    doc = {pid: i for i, pid in enumerate(sorted(st["by_pid"]))}
    assert len(doc) == 5926
    if build and not (s.DATA / "base170.jsonl").is_file():
        raise ValueError("Ключ --build предусмотрен только для созданного расширения")
    qs = ev.build() if build else m.questions()
    assert len(qs) == (184 if build else 170)
    # Замораживаем порядок списков на время опыта, повторные запросы оставляем в знаменателе.
    s.words = lru_cache(1024)(s.words)
    s.graph_channel = lru_cache(1024)(s.graph_channel)
    x.rerank = lru_cache(1024)(x.rerank)
    x.tfidf = lru_cache(1024)(x.tfidf)
    x.ppr = lru_cache(1024)(x.ppr)
    channels = ["words", "tfidf", "vector", "graph", "ppr", "hybrid", "rerank"]
    groups = ev.evaluate(qs, channels)
    groups["_ответ"] = ev.answer_level(qs)
    if build:
        (s.DATA / "search_numbers.json").write_text(
            json.dumps(groups, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")

    terms = {}
    records = []

    def codes(t):
        return sorted(terms.setdefault(w, len(terms)) for w in m._norm(t))

    for q in qs:
        question = q["question"]
        base = {c: ev.rank(question, c, 50) for c in ("words", "graph", "vector")}
        other = {c: ev.rank(question, c, 10) for c in channels if c not in base}
        assert base["vector"] and s.rrf(base)[:10] == other["hybrid"]
        if not build:
            # Извлечение выполняется в исходном графе. Для нового шаблона в образце нет правила.
            ids = other["hybrid"][:5]
            text = " ".join(st["by_pid"][d]["text"] for d in ids)
            route = agent.route(question)
            dst = text
            if route in ("граф", "глава"):
                name = next(e["id"] for e in st["entities"].values() if e["title"] == q["entity"])
                e = s.entity(name)
                dst = json.dumps(e["факты"], ensure_ascii=False) + " " + str(e.get("первая_глава"))
            answer = " и ".join(q["answer"])
            target = ev.stems(answer)
            audit = dict(expected=codes(answer), text=codes(m._extract_from_text(q, ids)),
                         graph=codes(m._extract_from_graph(q)), in_text=target <= ev.stems(text),
                         route=route, routed=target <= ev.stems(dst))
        else:
            audit = {}
        records.append(dict(id=q["id"], template=q["template"], gold=[doc[d] for d in q["gold"]],
                            query=sha256(question.encode()).hexdigest()[:16],
                            ranked={c: [doc[d] for d in lst] for c, lst in {**base, **other}.items()},
                            **audit))
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"))+"\n"
                           for r in records), encoding="utf-8")
    print("Строк", len(records), "вопросов", len({r["query"] for r in records}), out.name)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("course", "bge", "cross", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--build", action="store_true", help="В новой копии собрать 184 вопроса и оценить")
    measure(**vars(parser.parse_args()))

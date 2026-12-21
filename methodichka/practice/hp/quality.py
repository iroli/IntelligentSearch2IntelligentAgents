"""Повторяемые проверки § 15.2–15.4 на исходном или расширенном занятии 12."""
from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys

os.environ.update(HF_HUB_OFFLINE="1", P3_OFFLINE="1")
sys.dont_write_bytecode = True


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def corpus(d):
    sources = load(d / "entities.json")
    ch = load(d / "chapters.json")
    passages = [json.loads(x) for x in (d / "passages.jsonl").read_text(encoding="utf-8").splitlines()]
    catalog = {e["id"]: e for e in sources + ch}
    assert (len(load(d / "books.json")), len(ch), len(sources), len(catalog)) == (7, 199, 1281, 1480)
    assert all(e["url"].startswith("https://") and e["revid"] for e in catalog.values())
    assert len(passages) == len({p["id"] for p in passages}) == 5926
    for p in passages:
        parent = catalog[p["source"]]
        assert all(parent[k] == p[k] for k in ("url", "revid"))
        assert not ("{{" in p["text"] or "[[" in p["text"] or re.search(r"ottermore|Роулинг", p["section"]))
    aliases = Counter(a for e in sources for a in e["aliases"])
    counts = [len(p["text"].split()) for p in passages]
    assert (sum(aliases.values()), len(aliases)) == (409, 404)
    assert sum(n > 1 for n in aliases.values()) == 5
    assert {e["title"] for e in sources if "Грозный Глаз" in e["aliases"]} == {
        "Аластор Грюм", "Барти Крауч (младший)"}
    assert (min(counts), max(counts), sum(counts)) == (12, 275, 638672)
    assert (sum(n < 60 for n in counts), sum(n > 220 for n in counts)) == (1776, 180)
    missing = set(catalog) - {p["source"] for p in passages}
    assert len(missing) == 6 and not missing.intersection(c["id"] for c in ch)
    assert all({c["id"] for c in ch if e["id"] in c["cast"]} == set(e["appears_in"]) for e in sources)
    print("Слов", sum(counts), "длины", min(counts), max(counts), "статей без фрагмента", len(missing))


def shapes(root, explain):
    import hp_extras as x
    from rdflib import Graph, Namespace, RDF, OWL, Literal
    from pyshacl import validate
    hp, sh = Namespace(x.S.HPNS), Namespace("http://www.w3.org/ns/shacl#")
    data = Graph().parse(root / "data/hp_graph.ttl")
    forms = Graph().parse(root / "ontology/hp_shapes.ttl")
    ontology = Graph().parse(root / "ontology/hp.ttl")
    extra = (root / "data/subjects.json").exists()
    assert len(data) == 16610 + 14 * extra
    assert [len(set(ontology.subjects(RDF.type, t))) for t in
            (OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty)] == [33, 27+extra, 8]

    def check(additions=(), inference=True):
        graph = Graph()
        graph += data
        for t in additions:
            graph.add(t)
        ok, report, _ = validate(graph, shacl_graph=forms, ont_graph=ontology if inference else None,
                                 inference="rdfs" if inference else "none", advanced=True)
        problems = Counter(report.value(r, sh.sourceConstraintComponent)
                           for r in report.subjects(RDF.type, sh.ValidationResult))
        assert ok == (not problems)
        return problems

    assert not check()
    faults = [(hp.Гарри_Поттер, hp.родитель, hp.Сириус_Блэк), (hp.Глава_1_01, hp.номер, Literal(40)),
              (hp.Артур_Уизли, hp.супруг, hp.Рон_Уизли)]
    assert check(faults) == {sh.MaxCountConstraintComponent: 2, sh.MaxInclusiveConstraintComponent: 1,
                             sh.SPARQLConstraintComponent: 1}
    print("Три внесённые тройки, четыре сообщения SHACL")
    for t, word in [((hp.Школа_Чародейства_и_Волшебства_Хогвартс, hp.находится_в, hp.Хогсмид),
                     "находится_в"),
                    ((hp.Магл, RDF.type, hp.СтатусКрови), "СтатусКрови")]:
        assert not check([t])
        if explain:
            proof = x.explain_inconsistency([t])
            assert "DisjointClasses" in proof and word in proof
            print(proof.strip())

    inferred = Graph().parse(root / "data/hp_inferred.ttl")
    assert Counter(inferred.predicates()) == {
        hp.появляется_в: 6905, hp.действует_в_романе: 949, RDF.type: 331, hp.предок: 168,
        hp.дед_или_бабушка: 41, hp.находится_в: 17}
    grand = set(inferred.subject_objects(hp.дед_или_бабушка))
    base = set(data.subject_objects(hp.дед_или_бабушка_в_вики))
    assert (len(grand), len(base), len(grand & base)) == (41, 39, 38)
    for name, subset in [("Только вывод", grand-base), ("Только карточка", base-grand)]:
        print(name, [(str(a).split("#")[-1], str(b).split("#")[-1]) for a, b in sorted(subset)])
    if not extra:
        return
    assert len(set(data.subject_objects(hp.преподаёт))) == 14
    proposals = Graph().parse(root / "data/subject_candidates.ttl")
    assert len(proposals) == 15 and set(proposals)-set(data) == {(hp.Кассандра_Трелони,
                                                                 hp.преподаёт, hp.Прорицания)}
    assert not check(proposals)   # формы не читают поле «работа»
    more = [(hp.Помона_Стебль, hp.преподаёт, subject)
            for subject in (hp.Зельеварение, hp.Магловедение, hp.Прорицания)]
    assert check(more)[sh.MaxCountConstraintComponent] == 1
    bad = [(hp.Помона_Стебль, hp.преподаёт, hp.Слизерин)]
    assert check(bad, inference=False)[sh.ClassConstraintComponent] == 1
    # rdfs:range порождает именно тот тип, который затем проверяет sh:class.
    assert not check(bad, inference=True)
    print("Неверный тип обнаружен до вывода RDFS. Четвёртый предмет отклонён и после вывода.")
# Ответ проходит проверку по совокупности фрагментов, хотя приведённый адрес слаб.
def evidence():
    import hp_tools as t
    event = "Кто убил Альбуса Дамблдора?"
    result = t.t_search(event, mode="words", k=5)
    trace = result["trace"]
    cited = "Альбус_Дамблдор#765"
    texts = {r["фрагмент"]: r["текст"] for r in result["результаты"]}
    assert "снегг" not in texts[cited].lower() and any("снегг" in s.lower() for s in texts.values())
    true = f"Альбуса Дамблдора убил Северус Снегг [{cited}]."
    fake = "Его убил Сириус Блэк [Глава_6_99#1]."
    faculty = t.t_get_entity("Гарри Поттер")
    family = t.t_get_entity("Драко Малфой")
    checks = [t.t_verify_answer(true, trace), t.t_verify_answer(fake, trace),
              t.t_verify_answer("Гарри Поттер учился на факультете Пуффендуй.", faculty["trace"]),
              t.t_verify_answer("Родители Драко Малфоя — Артур Уизли и Молли Уизли.", family["trace"]),
              t.t_verify_answer("В данных ответа нет.", trace)]
    print("Пять ответов", [x["итог"] for x in checks])
    assert [x["итог"] for x in checks] == ["принят", "отклонён", "отклонён", "отклонён", "отказ"]
    assert all(r["противоречия"] for r in checks[2:4])
    assert t.t_verify_answer(true, family["trace"])["итог"] == "отклонён"
    direct = t.t_search("Кто убил профессора Дамблдора?", mode="words", k=5)
    first = direct["результаты"][0]
    assert first["фрагмент"] == "Филиус_Флитвик#5452"
    assert re.search("Снегг убил профессора Дамблдора", first["текст"])
    print(cited, "формально принят, фамилии нет. Новый запрос дал", first["фрагмент"])


def locations(root):
    """Заключение. Отдельно проверяем данные и ответ по заданному шаблону."""
    from rdflib import Graph, Namespace
    import hp_more as m
    import hp_search as s

    hp = Namespace(s.HPNS)
    raw = Graph().parse(root / "data/hp_graph.ttl")
    inferred = Graph().parse(root / "data/hp_inferred.ttl")
    ids = {e["title"]: hp[e["id"]] for e in s._load()["entities"].values()}
    questions = [q for q in m.questions() if q["template"] == "место"]
    repeats = Counter(q["question"] for q in questions)
    assert Counter(repeats.values()) == {1: 18, 2: 6}
    assert len({(q["question"], frozenset(m._norm(q["answer"][0]))) for q in questions}) == 30

    def stems(labels):
        return set(m._norm(", ".join(sorted(labels))))

    measured = Counter()
    changes = {}
    for q in questions:
        place = ids[q["entity"]]
        direct = {s._label(str(x)) for x in raw.objects(place, hp.находится_в)}
        derived = {s._label(str(x)) for x in inferred.objects(place, hp.находится_в)}
        all_names = direct | derived
        gold = set(m._norm(" и ".join(q["answer"])))
        assert stems(all_names) == set(m._norm(m._extract_from_graph(q)))
        measured["изменено"] += direct != all_names
        for prefix, labels in (("до", direct), ("после", all_names)):
            measured[prefix + ": равенство"] += stems(labels) == gold
            measured[prefix + ": включение"] += gold <= stems(labels)
        if (gold == stems(direct), gold <= stems(direct)) != (gold == stems(all_names), gold <= stems(all_names)):
            changes[q["id"]] = (sorted(direct), sorted(derived-direct))
        if q["id"] in ("q060", "q061"):
            assert direct == all_names == {"Англия", "Великобритания", "Лондон"}
    assert measured == {"изменено": 8, "до: равенство": 7, "после: равенство": 6,
                        "до: включение": 29, "после: включение": 30}
    assert set(changes) == {"q067", "q071"}
    assert changes["q071"] == (["Хогсмид"], ["Великобритания"])
    print("Местоположение", dict(measured), changes)


def numerical(root):
    import faiss
    import numpy as np
    import hp_search as s
    import hp_extras as x
    import hp_more as m
    faiss.omp_set_num_threads(1)
    # В этом опыте запрос строится из готовой строки матрицы с добавлением шума.
    matrix = np.load(root / "data/emb_bge_m3.npy", allow_pickle=False).astype("float32")
    s._load()["model"] = None, matrix, None
    print(x.ann_benchmark())
    del s._load()["model"]
    if len(m.questions()) == 170:
        chunks = m.chunking_compare()
        assert [r["ответ_в_контексте@5"] for r in chunks.values()] == [.747, .776, .729, .706]
        print(chunks)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--course", required=True, type=Path)
    p.add_argument("--explain", action="store_true", help="запустить объяснение Pellet с Java")
    p.add_argument("--faiss", action="store_true", help="опыт на векторах и нарезка текста")
    a = p.parse_args()
    folder = a.course.resolve() / "lecture_12"
    sys.path.insert(0, str(folder / "scripts"))
    corpus(folder / "data")
    shapes(folder, a.explain)
    evidence()
    locations(folder)
    if a.faiss:
        numerical(folder)

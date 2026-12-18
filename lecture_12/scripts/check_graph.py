"""Проверка графа практикума 3: формы SHACL (замкнутый мир) и вывод машиной Pellet (открытый мир).

Вход: ontology/hp.ttl, ontology/hp_shapes.ttl, data/hp_graph.ttl.
Выход: data/shacl_report.txt, data/hp_inferred.ttl (выведенные тройки), data/graph_numbers.json.
Pellet запускается через owlready2 и требует Java от 8 до 24.
Запуск: python3 scripts/check_graph.py [--no-reasoner]
"""
import argparse
import json
import pathlib
import time

from rdflib import RDF, Graph, Namespace

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ONT = ROOT / "ontology"
HP = Namespace("http://kurs.vmk.msu/hp#")


def shacl(data_graph):
    from pyshacl import validate
    shapes = Graph().parse(ONT / "hp_shapes.ttl")
    conforms, report_graph, text = validate(data_graph, shacl_graph=shapes, ont_graph=Graph().parse(ONT / "hp.ttl"),
                                            inference="rdfs", advanced=True, allow_warnings=True)
    SH = Namespace("http://www.w3.org/ns/shacl#")
    results = []
    for r in report_graph.subjects(RDF.type, SH.ValidationResult):
        results.append({"узел": str(report_graph.value(r, SH.focusNode)).split("#")[-1],
                        "путь": str(report_graph.value(r, SH.resultPath) or "").split("#")[-1],
                        "значение": str(report_graph.value(r, SH.value) or "").split("#")[-1],
                        "сообщение": str(report_graph.value(r, SH.resultMessage))})
    (DATA / "shacl_report.txt").write_text(text, encoding="utf-8")
    return conforms, results


def reason(asserted):
    """Pellet через owlready2: онтология и факты в одном мире; выведенные тройки — разность до и после."""
    import owlready2 as O
    tmp = DATA / "_reason.nt"
    full = Graph().parse(ONT / "hp.ttl")
    full += asserted
    full.serialize(tmp, format="nt", encoding="utf-8")
    world = O.World()
    onto = world.get_ontology(tmp.resolve().as_uri()).load()
    before = set(world.as_rdflib_graph())
    t = time.time()
    with onto:
        O.sync_reasoner_pellet(world, infer_property_values=True, infer_data_property_values=False, debug=0)
    seconds = time.time() - t
    after = set(world.as_rdflib_graph())
    tmp.unlink()
    inferred = Graph()
    inferred.bind("hp", HP)
    for s, p, o in after - before:
        if str(s).startswith(str(HP)) and str(p).startswith((str(HP), str(RDF))):
            inferred.add((s, p, o))
    return inferred, seconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-reasoner", action="store_true")
    args = ap.parse_args()
    g = Graph().parse(DATA / "hp_graph.ttl")
    numbers = {"троек": len(g)}

    conforms, results = shacl(g)
    numbers["shacl_соответствует"] = conforms
    numbers["shacl_нарушений"] = len(results)
    from collections import Counter
    numbers["shacl_по_сообщениям"] = dict(Counter(r["сообщение"] for r in results).most_common())
    print("SHACL:", "соответствует" if conforms else f"нарушений {len(results)}")
    for r in results[:15]:
        print("  ", r)

    if not args.no_reasoner:
        inferred, seconds = reason(g)
        inferred.serialize(DATA / "hp_inferred.ttl", format="turtle")
        by_pred = Counter(str(p).split("#")[-1] for _, p, _ in inferred)
        by_class = Counter(str(o).split("#")[-1] for _, p, o in inferred if p == RDF.type)
        numbers.update({"pellet_секунд": round(seconds, 1), "выведено_троек": len(inferred),
                        "выведено_по_свойствам": dict(by_pred.most_common()), "выведено_по_классам": dict(by_class.most_common(15))})
        # сверка: дедушки и бабушки по записи вики против выведенных цепочкой родитель∘родитель
        stated = {(s, o) for s, o in g.subject_objects(HP.дед_или_бабушка_в_вики)}
        derived = {(s, o) for s, o in inferred.subject_objects(HP.дед_или_бабушка)}
        numbers["дедушки_бабушки"] = {"в_вики": len(stated), "выведено": len(derived), "совпало": len(stated & derived),
                                     "только_в_вики": len(stated - derived), "только_выведено": len(derived - stated)}
        print(f"Pellet: {seconds:.1f} с, выведено троек {len(inferred)}")
        print("  по свойствам:", by_pred.most_common(10))
        print("  по классам:", by_class.most_common(10))
        print("  дедушки и бабушки:", numbers["дедушки_бабушки"])
    (DATA / "graph_numbers.json").write_text(json.dumps(numbers, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

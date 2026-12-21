"""Выгрузка сущностей из RDF и два опыта с Лувеном. Нужны rdflib и NetworkX."""
import argparse
import json
from pathlib import Path

import networkx as nx
from rdflib import Graph, Namespace, RDF, RDFS, SKOS, URIRef

from ch04 import edges
from retrieval import DATA

BASE = Namespace("http://example.org/onegin#")
EVENTS = {"Праздник", "Объяснение", "Событие", "Письмо"}
CATEGORIES = EVENTS | {"ГлавныйГерой", "Второстепенный", "Место"}


def local(node):
    return str(node).removeprefix(str(BASE))


def describe():
    graph = Graph().parse(DATA / "onegin_relations.ttl")
    nodes = {}
    for entity in sorted(set(graph.subjects(RDF.type))):
        types = sorted({local(k) for k in graph.objects(entity, RDF.type)} & CATEGORIES)
        if types:
            names = list(graph.objects(entity, RDFS.label))
            assert len(names) == 1
            nodes[local(entity)] = dict(title=str(names[0]), types=types,
                                         alias=sorted(str(a) for a in graph.objects(entity, SKOS.altLabel)))
    triples = {(local(s), local(p), local(o)) for s, p, o in graph
               if isinstance(o, URIRef) and local(s) in nodes and local(o) in nodes}
    assert triples == {t for t in edges() if t[0] in nodes and t[2] in nodes}
    return nodes, triples


def louvain(g, gamma=1., weight="weight"):
    groups = nx.community.louvain_communities(g, weight=weight, seed=7, resolution=gamma)
    return sorted([sorted(group) for group in groups], key=lambda c: (-len(c), c))


def create():
    nodes, triples = describe()
    g = nx.Graph()
    g.add_nodes_from(nodes)
    for a, p, b in sorted(triples):
        g.add_edge(a, b, weight=g.get_edge_data(a, b, {}).get("weight", 0) + 1)
    print("NetworkX", nx.__version__, len(g), g.number_of_edges(), g.size(weight="weight"))
    output = dict(nodes=nodes, seed=7, partitions={})
    for gamma, weight in [(1., "weight"), (2., "weight"), (1., None)]:
        c = louvain(g, gamma, weight)
        key = str(int(gamma)) if weight else "unweighted"
        output["partitions"][key] = c
        md = nx.community.modularity
        print(key, "размеры", list(map(len, c)), "Q при γ=1", round(md(g, c, weight=weight), 6),
              "при исходной γ", round(md(g, c, weight=weight, resolution=gamma), 6))
    print("Последовательное свёртывание при γ=1")
    for level in nx.community.louvain_partitions(g, weight="weight", resolution=1., seed=7):
        print(sorted(map(len, level), reverse=True), round(nx.community.modularity(g, level), 5))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="новый файл JSON для сравнения")
    opt = parser.parse_args()
    obj = create()
    if opt.write:
        with opt.write.open("x", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write("\n")
    else:
        ref = json.loads((DATA / "graph/onegin.json").read_text(encoding="utf-8"))
        if obj != ref:
            raise SystemExit("Результат изменился. Сверьте версии и порядок входа алгоритма.")
        print("Состав узлов и сообществ совпал.")


if __name__ == "__main__":
    main()

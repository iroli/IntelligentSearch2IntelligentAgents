"""Проверка связей в восьми новых вопросах к правилам зачёта. Нужна RDFLib."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import shutil

from rdflib import Graph, Namespace, RDFS

from retrieval import DATA, read_csv

FOLDER = DATA / "credit"
NS = Namespace("http://example.org/zachet.owl#")


def resolve(question, graph):
    number = re.search(r"\b\d+\.\d+\b", question)
    quoted = re.search(r"«([^»]+)»", question)
    if not number and not quoted:
        return None
    matches = set()
    for subject, title in graph.subject_objects(RDFS.label):
        if ((number and str(title).split()[0] == number[0])
                or (quoted and str(title).casefold() == quoted[1].casefold())):
            matches.add(subject)
    return next(iter(matches)) if len(matches) == 1 else None


def query(text, graph):
    node = resolve(text, graph)
    if not node:
        return None, []
    subject = text.casefold()
    inverse = "зависят от" in subject
    if not inverse and not re.search(r"опирается|определяет|использует|нужны?|нужен", subject):
        return None, []
    if "требован" in subject:
        target = "Требование"
    elif "термин" in subject:
        target = "Термин"
    else:
        return None, []
    relation = "?answer :зависит_от ?start ." if inverse else "?start :зависит_от ?answer ."
    statement = ("PREFIX : <http://example.org/zachet.owl#> SELECT DISTINCT ?answer WHERE { "
                 + relation + " ?answer a ?kind } ORDER BY ?answer")
    selected = graph.query(statement, initBindings={"start": node, "kind": NS[target]})
    return str(node).split("#")[-1], [str(row[0]).split("#")[-1] for row in selected]


def example():
    graph = Graph().parse(FOLDER/"ontology.ttl")
    data = read_csv(FOLDER/"relations.csv")
    result = {}
    for row in data:
        root, candidates = query(row["запрос"], graph)
        print(row["id"], root, candidates)
        assert root == row["источник"]
        assert set(candidates) == {x.split(":")[0] for x in row["релевантные"].split(";")}
        result[row["id"]] = candidates
    assert query("Какой термин нужен для пункта 9.9", graph) == (None, [])
    assert query("Кто подписал пункт 3.4?", graph) == (None, [])
    assert query("Что называют заданием?", graph) == (None, [])
    return result


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="новый каталог с вопросами, документами и выдачей")
    args = p.parse_args()
    found = example()
    if args.out:
        args.out.mkdir(parents=True)
        shutil.copyfile(FOLDER/"corpus.csv", args.out/"corpus.csv")
        shutil.copyfile(FOLDER/"relations.csv", args.out/"queries.csv")
        (args.out/"graph.json").write_text(json.dumps(found, indent=1)+"\n", encoding="utf-8")

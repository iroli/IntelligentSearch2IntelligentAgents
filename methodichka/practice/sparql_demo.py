"""Примеры главы 4. Нужна RDFLib. Запросы выполняются только на локальных файлах."""
from rdflib import Dataset, Graph, Namespace, RDF, RDFS, URIRef
from ch01 import DATA, links, layers, rows
from ch04 import edges

NS = Namespace("http://example.org/onegin#")
G = Namespace("http://example.org/graph/")
PREFIXES = """
PREFIX : <http://example.org/onegin#>
PREFIX g: <http://example.org/graph/>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
"""
REVIEW = "PREFIX : <http://example.org/review.owl#>\n"


def source():
    ds = Dataset(default_union=False)
    rel, txt = ds.graph(G.relations), ds.graph(G.text)
    rel.parse(DATA / "onegin_relations.ttl")
    txt.parse(DATA / "onegin_text.ttl")
    return ds, rel, txt


def short(x):
    return str(x).rsplit("#", 1)[-1]


def editor():
    graph = Graph().parse(DATA / "review.owl")
    assert len(graph) == 565
    found = graph.query(REVIEW + """
    SELECT DISTINCT ?p WHERE {
      ?r :на_статью ?s . ?s :организация_авторов :МГУ .
      ?r :рецензент ?p .
    } ORDER BY ?p""")
    reviewers = [short(r.p) for r in found]
    assert reviewers == ["Rv1", "Rv2", "Rv3", "Rv6"]
    assigned = "SELECT ?p WHERE { ?r :на_статью :P8 . ?r :рецензент ?p . "
    assert [short(r.p) for r in graph.query(REVIEW + assigned + "}")] == ["Rv5"]
    assert not list(graph.query(REVIEW + assigned + "?r :сдано ?d }"))
    for op, expected in [("", set(links()["R65"])),
                         ("+", set().union(*layers(links(), "R65")))]:
        query = "SELECT ?x WHERE { :R65 :зависит_от" + op + " ?x }"
        assert {short(r.x) for r in graph.query(REVIEW + query)} == expected
        print("R65, зависит_от" + op, len(expected), sorted(expected))
    print("Рецензировали статьи из МГУ", reviewers)


def check_documents(graph):
    """Сопоставить все строки из главы 6 с узлами класса «Строфа»."""
    docs = rows("onegin_stanzas.csv")
    units = list(graph.subjects(RDF.type, NS.Строфа))
    by_id = {str(graph.value(s, RDFS.label, any=False)): s for s in units}
    assert len(docs) == len(units) == len(by_id) == 360
    assert {r["id"] for r in docs} == set(by_id)
    fields = {"глава": NS.глава, "строфа": NS.номер,
              "название": NS.перваяСтрока, "текст": NS.текст}
    for r in docs:
        s = by_id[r["id"]]
        for name, field in fields.items():
            assert str(graph.value(s, field, any=False)) == r[name], (r["id"], name)
    print("Сверены CSV и RDF. К классу «Строфа» отнесено", len(by_id), "записей, включая оба письма.")


def run():
    editor()
    ds, rel, txt = source()
    check_documents(txt)
    both = rel + txt
    projection = {tuple(short(x) for x in row) for row in both
                  if all(isinstance(x, URIRef) and x.startswith(NS) for x in row)}
    assert projection == edges()

    def select(query, graph=both):
        return list(graph.query(PREFIXES + query))

    def count(pattern):
        return len(select("SELECT * WHERE { " + pattern + " }"))

    sizes = select("SELECT ?g (COUNT(*) AS ?n) WHERE { GRAPH ?g { ?s ?p ?o } } GROUP BY ?g", ds)
    assert {g: int(n) for g, n in sizes} == {G.relations: 269, G.text: 2453}
    assert not select("SELECT * WHERE { ?s :сестра ?o }", ds)
    assert len(list(rel.triples((NS.Татьяна, None, None)))) == 10
    assert count(":Татьяна ?свойство ?значение") == 112
    assert count('?x skos:altLabel "Таня"') == 0
    assert count('?x skos:altLabel "Таня"@ru') == 1
    second = select("""
    SELECT ?сестра ?жених ?секундант WHERE {
      :Татьяна :сестра ?сестра .
      ?жених :жених ?сестра .
      ?секундант :секундант ?жених .
    }""")
    assert [list(map(short, row)) for row in second] == [["Ольга", "Ленский", "Зарецкий"]]
    test = rel + Graph()
    test.add((NS.Другой, NS.жених, NS.Иная))
    good = ":Татьяна :сестра ?s . ?x :жених ?s ."
    assert len(select("SELECT ?x WHERE { " + good + " }", test)) == 1
    bad = good.replace(":жених ?s", ":жених ?t")
    assert len(select("SELECT ?x WHERE { " + bad + " }", test)) == 2

    def seconds(pattern):
        full = "SELECT ?x ?z WHERE { " + pattern + " ?z :секундант ?x }"
        return {(short(x), short(z)) for x, z in select(full, test)}

    # Пока у второго жениха нет секунданта, последняя тройка скрывает ошибку.
    first = {("Ленский", "Зарецкий")}
    assert seconds(good) == seconds(bad) == first
    test.add((NS.ИнойСекундант, NS.секундант, NS.Другой))
    assert seconds(good) == first
    assert seconds(bad) == first | {("Другой", "ИнойСекундант")}
    print("Число пар с секундантами после добавления связи", len(seconds(good)), len(seconds(bad)))
    assert count("?e :глава ?n FILTER(?n >= 6)") == 150
    assert count("?e a/rdfs:subClassOf* :Событие . ?e :глава ?n FILTER(?n >= 6)") == 7
    assert count("?e a :ГлавныйГерой . ?e :муж ?h") == 1
    heroes = select("SELECT ?e ?h WHERE { ?e a :ГлавныйГерой . OPTIONAL { ?e :муж ?h } }")
    assert len(heroes) == 4 and sum(h is None for _, h in heroes) == 3
    incident = select("""
    SELECT ?p ?x ?d WHERE {
      { :Ленский ?p ?x BIND("из" AS ?d) }
      UNION { ?x ?p :Ленский BIND("в" AS ?d) }
    }""", rel)
    assert (NS.секундант, NS.Зарецкий, "в") in [(p, x, str(d)) for p, x, d in incident]
    for form in ("FILTER NOT EXISTS", "MINUS"):
        missing = select("SELECT ?x WHERE { ?x a/rdfs:subClassOf* :Персонаж . "
                         + form + " { ?x :упомянут ?s } }")
        assert {short(x) for x, in missing} == {"Ларина", "Дядя", "Автор"}
    cl = "?x a/rdfs:subClassOf* :Персонаж . "
    constant = "{ :Татьяна :сестра :Ольга }"
    assert count(cl + "MINUS " + constant) == 11
    assert count(cl + "FILTER NOT EXISTS " + constant) == 0
    hits = select("""
    SELECT ?герой (COUNT(DISTINCT ?с) AS ?строф)
    WHERE { ?герой :упомянут ?с }
    GROUP BY ?герой ORDER BY DESC(?строф) ?герой""")
    assert [int(n) for _, n in hits] == [102, 92, 43, 28, 13, 7, 2, 2]
    print("Строфы с упоминаниями", [(short(x), int(n)) for x, n in hits])
    chapters = select("""
    SELECT ?n (COUNT(?s) AS ?k) WHERE { :Ленский :упомянут ?s . ?s :глава ?n }
    GROUP BY ?n HAVING (COUNT(?s) >= 5) ORDER BY DESC(?k)""")
    assert tuple(map(int, chapters[0])) == (6, 14)
    assert count(":письмо_Онегина :следует+ ?x") == 10
    assert count(":гибель_Ленского ^:привелоК+ ?x") == 4
    assert count(":именины :привелоК+ ?x") == 4
    assert count(":Татьяна :сестра/^:жених ?x") == 1
    assert count(":Татьяна (:сестра|:мать|:муж|:няня) ?x") == 4
    assert count("?e a :Событие") == 5
    assert count("?e a/rdfs:subClassOf* :Событие") == 12
    assert count(":Татьяна ?p ?y . ?p rdfs:subPropertyOf* :родня") == 3
    assert not bool(both.query(PREFIXES + "ASK { :Ленский :жених :Татьяна }"))
    assert not bool(both.query(PREFIXES + "ASK { :Зарецкий :секундант :Онегин }"))
    assert select("SELECT ?x WHERE { ?x :секундант :Онегин }")[0].x == NS.Гильо
    built = rel.query(PREFIXES + """
    CONSTRUCT { ?a :знакомы ?b } WHERE {
      ?событие :участник ?a, ?b .
      FILTER(STR(?a) < STR(?b))
    }""").graph
    assert len(built) == 17 and not set(rel) & set(built)
    neighbors = select("""
    SELECT ?старт
      (GROUP_CONCAT(DISTINCT ?имя; separator=", ") AS ?кто)
    WHERE {
      VALUES ?старт { :Зарецкий :Филипьевна }
      GRAPH g:relations {
        { ?старт ?p1 ?через } UNION { ?через ?p1 ?старт }
        { ?через ?p2 ?сосед } UNION { ?сосед ?p2 ?через }
        ?сосед a/rdfs:subClassOf* :Персонаж .
        FILTER(?p1 != rdf:type && ?p2 != rdf:type && ?сосед != ?старт)
        BIND(STRAFTER(STR(?сосед), "#") AS ?имя)
      }
    } GROUP BY ?старт""", ds)
    named = {short(a): set(str(b).split(", ")) for a, b in neighbors}
    print("Два шага", {k: sorted(v) for k, v in sorted(named.items())})
    assert named == {"Зарецкий": {"Онегин", "Ленский", "Ольга", "Гильо"},
                     "Филипьевна": {"Ларина", "Ольга", "Князь"}}
    answer = select("""
    SELECT DISTINCT ?номер WHERE {
      GRAPH g:relations {
        ?e :ответНа :письмо_Татьяны . ?e :вСтрофах ?с .
      }
      GRAPH g:text { ?с rdfs:label ?номер }
    } ORDER BY ?номер""", ds)
    assert [str(x) for x, in answer] == ["4.XII", "4.XIII", "4.XIV", "4.XV", "4.XVI"]
    print("Ответ Онегина", [str(x) for x, in answer])
    for token, n in [("письм", 18), ("письмо", 11)]:
        assert count('?s :текст ?t FILTER(CONTAINS(LCASE(STR(?t)), "' + token + '"))') == n
    print("Проверки запросов и проекции CSV пройдены.")


if __name__ == "__main__":
    run()

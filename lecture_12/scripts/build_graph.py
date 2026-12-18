"""Граф знаний практикума 3: карточки вики и состав глав в тройки RDF по онтологии ontology/hp.ttl.

Вход: data/books.json, data/chapters.json, data/entities.json. Выход: data/hp_graph.ttl (утверждённые факты).
Значение поля карточки становится связью, только если ссылка ведёт на сущность нужного класса: так отсекаются
ссылки на фильмы, игры и сайты, которые встречаются в карточках.
Запуск: python3 scripts/build_graph.py
"""
import json
import pathlib
import re
import sys

from rdflib import RDF, RDFS, Graph, Literal, Namespace, URIRef
from rdflib.namespace import SKOS, XSD

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import wikitext as W  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
HP = Namespace("http://kurs.vmk.msu/hp#")

HOUSE_CATEGORY = {"Гриффиндорцы": "Гриффиндор", "Слизеринцы": "Слизерин", "Когтевранцы": "Когтевран", "Пуффендуйцы": "Пуффендуй"}
BLOOD = [("чистокров", "Кровь_чистокровный"), ("полукров", "Кровь_полукровка"), ("маглорожд", "Кровь_маглорождённый"), ("магл", "Кровь_магл")]
PARENT_OF_SUBJECT = {"отец", "мать"}                      # Y — родитель субъекта
CHILD_OF_SUBJECT = {"сын", "дочь"}                         # субъект — родитель Y
SPOUSE = {"муж", "жена", "супруг", "супруга"}
SIBLING = {"брат", "сестра", "старший брат", "младший брат", "старшая сестра", "младшая сестра", "брат-близнец", "сестра-близнец"}
GRAND = {"дед", "дедушка", "бабушка"}
ORG_TYPES = {"Организация", "Команда", "Школа"}
PLACE_TYPES = {"Место", "Здание", "Помещение"}          # Школа — организация, местом она не считается
ITEM_TYPES = {"Предмет", "ВолшебнаяПалочка", "Метла", "Крестраж"}


def main():
    books = json.loads((DATA / "books.json").read_text(encoding="utf-8"))
    chapters = json.loads((DATA / "chapters.json").read_text(encoding="utf-8"))
    entities = json.loads((DATA / "entities.json").read_text(encoding="utf-8"))
    by_title = {e["title"]: e for e in entities}
    for e in entities:
        for a in e["aliases"]:
            by_title.setdefault(a, e)

    g = Graph()
    g.bind("hp", HP)
    g.bind("skos", SKOS)
    node = lambda e: HP[e["id"]]  # noqa: E731

    def target(title, types):
        e = by_title.get(title)
        return e if e and e["type"] in types else None

    def links(e, *names):
        out = []
        for n in names:
            if n in e["fields"]:
                out += W.link_targets(e["fields"][n])
        return out

    stats = {}

    def add(s, p, o, key):
        g.add((s, p, o))
        stats[key] = stats.get(key, 0) + 1

    # сущности: класс, имя, синонимы, источник
    for e in entities:
        s = node(e)
        g.add((s, RDF.type, HP[e["type"]]))
        g.add((s, RDFS.label, Literal(e["title"], lang="ru")))
        for a in e["aliases"]:
            g.add((s, SKOS.altLabel, Literal(a, lang="ru")))
        g.add((s, HP.источник, Literal(e["url"])))
        g.add((s, HP.правка, Literal(e["revid"])))

    # романы и главы
    roman_id = {}
    for b in books:
        e = by_title[b["title"]]
        roman_id[b["id"]] = node(e)
        g.add((node(e), HP.номер, Literal(b["number"], datatype=XSD.integer)))
        g.add((node(e), HP.год_издания, Literal(b["year"], datatype=XSD.integer)))
    by_id = {e["id"]: e for e in entities}
    for c in chapters:
        s = HP[c["id"]]
        g.add((s, RDF.type, HP.Глава))
        g.add((s, RDFS.label, Literal(c["title"], lang="ru")))
        g.add((s, HP.номер, Literal(c["number"], datatype=XSD.integer)))
        g.add((s, HP.глава_романа, roman_id[c["book"]]))
        g.add((s, HP.источник, Literal(c["url"])))
        for x in c["cast"]:
            if by_id[x]["type"] != "Роман":
                add(HP[x], HP.действует_в, s, "действует_в")
        for x in c["mentioned"]:
            if by_id[x]["type"] != "Роман":
                add(HP[x], HP.упоминается_в, s, "упоминается_в")

    for e in entities:
        s, f, t = node(e), e["fields"], e["type"]
        if t in ("Персонаж", "Животное"):
            house = next((target(x, {"Факультет"}) for x in links(e, "факультет") if target(x, {"Факультет"})), None)
            if not house:
                cat = next((HOUSE_CATEGORY[c] for c in e["categories"] if c in HOUSE_CATEGORY), None)
                house = by_title.get(cat) if cat else None
            if house:
                add(s, HP.учился_на_факультете, node(house), "учился_на_факультете")
            blood = W.plain(f.get("кровь", "")).lower()
            for key, val in BLOOD:
                if key in blood.split("(")[0]:
                    add(s, HP.статус_крови, HP[val], "статус_крови")
                    break
            for x in links(e, "вид"):
                sp = target(x, {"ВидСущества", "Понятие"})
                if sp:
                    g.add((node(sp), RDF.type, HP.ВидСущества))
                    add(s, HP.вид, node(sp), "вид")
            for x in links(e, "лояльность"):
                o = target(x, ORG_TYPES)
                fam = target(x, {"Семья"})
                if o:
                    add(s, HP.член_организации, node(o), "член_организации")
                elif fam:
                    add(s, HP.член_семьи, node(fam), "член_семьи")
            for x in links(e, "палочка"):
                w = target(x, {"ВолшебнаяПалочка"})
                if w:
                    add(s, HP.владеет, node(w), "владеет")
            sex = W.plain(f.get("пол", "")).lower()
            if sex.startswith(("муж", "самец", "кобель")):
                g.add((s, HP.пол, Literal("Мужской")))
            elif sex.startswith(("жен", "самка")):
                g.add((s, HP.пол, Literal("Женский")))
            for fld, prop in (("родился", HP.родился), ("родилась", HP.родился), ("умер", HP.умер), ("умерла", HP.умер)):
                if f.get(fld):
                    v = W.plain(f[fld]).split("\n")[0].strip()
                    if v:
                        g.add((s, prop, Literal(v)))
            pat = W.plain(f.get("патронус", ""))
            if pat and not re.search(r"LEGO|Pottermore|Нет|Бестелесн|неизвест", pat, re.I):
                g.add((s, HP.патронус, Literal(pat.split("\n")[0])))
            for x in links(e, "супруг", "супруга"):
                o = target(x, {"Персонаж"})
                if o and o["id"] != e["id"]:
                    add(s, HP.супруг, node(o), "супруг")
            # строки поля «семья»: [[Имя]] (родство)
            for line in re.split(r"\n|<br\s*/?>", f.get("семья", "")):
                ts = W.link_targets(line)
                m = re.search(r"\]\][^()\[]*\(([^)]+)\)", re.sub(r"<ref.*?(</ref>|/>)", "", line))
                if not ts or not m:
                    continue
                rel = m.group(1).strip().lower()
                o = target(ts[0], {"Персонаж"})
                if not o or o["id"] == e["id"] or "возможно" in rel or "?" in rel:
                    continue
                if rel in PARENT_OF_SUBJECT:
                    add(s, HP.родитель, node(o), "родитель")
                elif rel in CHILD_OF_SUBJECT:
                    add(node(o), HP.родитель, s, "родитель")
                elif rel in SPOUSE:
                    add(s, HP.супруг, node(o), "супруг")
                elif rel in SIBLING:
                    add(s, HP.брат_или_сестра, node(o), "брат_или_сестра")
                elif rel in GRAND:
                    add(s, HP.дед_или_бабушка_в_вики, node(o), "дед_или_бабушка_в_вики")
        elif t == "Факультет":
            for fld, prop, types in (("основатель", HP.основатель, {"Персонаж"}), ("декан", HP.декан, {"Персонаж"}),
                                     ("призрак", HP.привидение_факультета, {"Персонаж"}), ("гостиная", HP.гостиная, PLACE_TYPES | {"Понятие"})):
                for x in links(e, fld):
                    o = target(x, types)
                    if o:
                        add(s, prop, node(o), prop.split("#")[-1])
        elif t == "Семья":
            for x in links(e, "Члены семьи"):
                o = target(x, {"Персонаж"})
                if o:
                    add(node(o), HP.член_семьи, s, "член_семьи")
        elif t in ORG_TYPES:
            for x in links(e, "Основатель"):
                o = target(x, {"Персонаж"})
                if o:
                    add(s, HP.основатель, node(o), "основатель")
            for x in links(e, "Принадлежит"):
                o = target(x, ORG_TYPES)
                if o and o["id"] != e["id"]:
                    add(s, HP.входит_в, node(o), "входит_в")
            for x in links(e, "Штаб"):
                o = target(x, PLACE_TYPES)
                if o:
                    add(s, HP.штаб, node(o), "штаб")
        if t in PLACE_TYPES:
            for x in links(e, "location", "affiliation"):
                o = target(x, PLACE_TYPES)
                if o and o["id"] != e["id"]:
                    add(s, HP.находится_в, node(o), "находится_в")
        if t in ITEM_TYPES:
            for x in links(e, "owners", "owner"):
                o = target(x, {"Персонаж"})
                if o:
                    add(node(o), HP.владеет, s, "владеет")
        if t == "Заклинание":
            for fld, prop in (("Формула", HP.формула), ("Эффект", HP.эффект)):
                if f.get(fld):
                    g.add((s, prop, Literal(W.plain(f[fld]).split("\n")[0])))
        if t == "Зелье":
            if f.get("effect"):
                g.add((s, HP.эффект, Literal(W.plain(f["effect"]).split("\n")[0])))
            for x in links(e, "inventor"):
                o = target(x, {"Персонаж"})
                if o:
                    add(s, HP.изобретатель, node(o), "изобретатель")

    g.add((HP.дед_или_бабушка_в_вики, RDF.type, URIRef("http://www.w3.org/2002/07/owl#ObjectProperty")))
    g.add((HP.дед_или_бабушка_в_вики, RDFS.label, Literal("дедушка или бабушка по записи вики", lang="ru")))
    g.serialize(DATA / "hp_graph.ttl", format="turtle")
    print("троек:", len(g))
    for k, v in sorted(stats.items(), key=lambda kv: -kv[1]):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

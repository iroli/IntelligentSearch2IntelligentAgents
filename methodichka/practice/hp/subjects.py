"""Три стадии работы с полем «работа». См. § 15.6 и разбор заданий."""
from collections import Counter
import json
import re

from wikitext import link_targets


def build_subjects(data, graph, ns, people, by_title):
    from rdflib import Graph
    # Эти же правила разрешения имён применяет build_graph.py из курса.
    primary = {r["title"]: r for r in people}
    direct, full, audit = Counter(), Counter(), []
    proposed = Graph()
    proposed.bind("hp", ns)
    work = [e for e in people if e["type"] == "Персонаж" and e["fields"].get("работа")]
    for e in work:
        for line in e["fields"]["работа"].splitlines():
            for link in link_targets(line):
                direct[primary.get(link, {}).get("type", "—")] += 1
                subject = by_title.get(link, {})
                full[subject.get("type", "—")] += 1
                if subject.get("type") != "УчебнаяДисциплина":
                    continue
                triple = ns[e["id"]], ns.преподаёт, ns[subject["id"]]
                proposed.add(triple)
                # Первая проверка роли в той же строке. Гипотезы для этой версии
                # карточек сверены по полю и номеру правки, указанным ниже.
                marker = re.search(r"\b(профессор|преподавател)\w*", line, re.I)
                if marker:
                    graph.add(triple)
                audit.append(dict(person=e["id"], discipline=subject["id"], via=link,
                                  url=e["url"], revision=e["revid"], field="работа",
                                  evidence=marker[0] if marker else None, retained=bool(marker)))
    proposed.serialize(data / "subject_candidates.ttl", format="turtle")
    result = dict(cards=len(work), direct=direct, full=full, audit=audit)
    (data / "subjects.json").write_text(json.dumps(result, ensure_ascii=False, indent=1)+"\n",
                                       encoding="utf-8")
    print("По типу ссылки", len(proposed), "после проверки роли", sum(r["retained"] for r in audit))


def extend(s, gold_passages):
    from rdflib import Namespace
    frozen = s.DATA / "base170.jsonl"
    qs = [json.loads(x) for x in frozen.read_text(encoding="utf-8").splitlines()]
    assert len(qs) == len({q["id"] for q in qs}) == 170
    st = s._load()
    entries = {s.HPNS + e["id"]: e for e in st["entities"].values()}
    ns = Namespace(s.HPNS)
    # Сортируем пары явно. ORDER BY при построении исходных шести групп не задан.
    pairs = sorted(s.graph().subject_objects(ns.преподаёт))
    for teacher, subject in pairs:
        person, answer = entries[str(teacher)], entries[str(subject)]["title"]
        name = person["title"]
        gender = person["fields"].get("пол", "")
        verb = "преподавала" if "женск" in gender.lower() else "преподавал"
        gold = gold_passages(person["id"], [answer])
        if gold:
            qs.append(dict(id=f"q{len(qs):03}", template="предмет", question=(
                f"Какой предмет {verb} в Хогвартсе {name}?"), entity=name,
                answer=[answer], gold=gold))
    if len(qs) != 184 or not all(set(q["gold"]) and set(q["gold"]) <= set(st["by_pid"]) for q in qs):
        raise ValueError("Изменилась выборка или разметка")
    (s.DATA / "eval_questions.jsonl").write_text(
        "".join(json.dumps(q, ensure_ascii=False)+"\n" for q in qs), encoding="utf-8")
    print("К 170 записям добавлено", len(qs)-170)
    return qs

"""Раздельные оценки результата извлечения, прохода по графу и сводок."""
import json

from ch04 import measures
from extraction_demo import PREDICATES, SCHEMA, SYSTEM, batches
from graph_search import Onegin
from local_llm import fingerprint, read_log
from reports_demo import GRAPH, RUBRIC, data, overview


# Явная привязка имён только для шестой главы. «Поэт», «друг» и «француз» без имени не отождествляем.
ALIASES = {
    "Онегин": ["Евгений", "Евгений Онегин", "Онегина"],
    "Ленский": ["Владимир", "Владимира", "Ленского"],
    "Татьяна": ["Таня", "Татьяны"],
    "Гильо": ["Француз Гильо", "monsieur Guillot"],
    "Ольга": ["Оленька"],
    "Зарецкий": ["Зарецкого"],
    "гибель_Ленского": ["гибель Ленского", "смерть Ленского"],
    "вызов": ["вызов на дуэль"],
}


class Replay:
    def __init__(self, path, task, source):
        self.header, self.items = read_log(path)
        self.used = set()
        if self.header["task"] != task or self.header["inputs"] != fingerprint(source):
            raise ValueError("Протокол относится к другому опыту или к другой версии данных")

    def ask(self, key, system, prompt, limit, schema=None):
        if key in self.used:
            raise ValueError(key)
        h = self.header
        msg = dict(model=h["model"], options=dict(h["options"], num_predict=limit), think=h["think"],
                   stream=False, messages=[{"role": "system", "content": system},
                                           {"role": "user", "content": prompt}])
        if schema is not None:
            msg["format"] = schema
        record = self.items[key]
        if fingerprint(msg) != record["request"]:
            raise ValueError(f"Для {key} изменились текст или условия")
        self.used.add(key)
        return record["answer"]

    def check(self):
        if set(self.items) != self.used:
            raise ValueError("В протоколе есть лишние ответы")


def costs(items, include):
    subset = [r for key, r in items.items() if include(key)]
    return (len(subset), sum(r["tokens_in"] for r in subset), sum(r["tokens_out"] for r in subset),
            round(sum(r["seconds"] for r in subset), 2))


def verify_extraction(path):
    src = batches()
    replay = Replay(path, "extract-6", src)
    for key, text in src.items():
        first = replay.ask(key + "/1", SYSTEM, text, 480, SCHEMA)
        second = (text + "\n\nУже выписано из этих строф\n" + first +
                  "\nДобавь только пропущенные имена и связи. Не повторяй предыдущих.")
        replay.ask(key + "/2", SYSTEM, second, 480, SCHEMA)
    replay.check()
    return replay.items


def pairs(facts):
    return {tuple(sorted((a, b))) for a, p, b in facts}


def sixth(graph):
    nodes = {a for a, docs in graph.links.items() if any(doc.startswith("6.") for doc in docs)}
    facts = {t for t in graph.facts if {t[0], t[2]} <= nodes}
    return nodes, facts


def score_extraction(items, graph, passes=2):
    nodes, gold = sixth(graph)
    names, proposals, unresolved, invalid = set(), set(), set(), []
    aliases = {label: n for n in sorted(nodes) for label in [n, *ALIASES.get(n, [])]}
    for key, record in items.items():
        if int(key.split("/")[-1]) > passes:
            continue
        try:
            obj = json.loads(record["answer"])
            if (record["stop"] != "stop" or set(obj) != {"names", "facts"}
                    or not isinstance(obj["names"], list) or not isinstance(obj["facts"], list)
                    or len(obj["names"]) > 10 or len(obj["facts"]) > 8
                    or not all(isinstance(a, str) and a.strip() for a in obj["names"])
                    or not all(set(t) == {"s", "p", "o"} and t["p"] in PREDICATES
                               and all(isinstance(v, str) and v.strip() for v in t.values())
                               for t in obj["facts"])):
                raise ValueError(key)
        except (KeyError, TypeError, ValueError):
            invalid.append(key)
            continue
        names.update(name.strip() for name in obj["names"])
        for t in obj["facts"]:
            a, p, b = (t[x].strip() for x in ("s", "p", "o"))
            names.update([a, b])
            if a in aliases and b in aliases:
                proposals.add((aliases[a], p, aliases[b]))
            else:
                unresolved.add((a, p, b))
    matched = {aliases[a] for a in names if a in aliases}
    mapped = sum(n in aliases for n in names)
    return dict(names=len(names), mapped=mapped, nodes=sorted(matched),
                fragmentation=mapped/len(matched) if matched else None, invalid=invalid,
                not_scored=len(unresolved), pairs=(len(pairs(proposals) & pairs(gold)), len(pairs(proposals)), len(pairs(gold))),
                facts=(len(proposals & gold), len(proposals), len(gold)),
                pair_pr=measures(pairs(proposals), pairs(gold)), fact_pr=measures(proposals, gold),
                hits=sorted(proposals & gold), extra=sorted(proposals-gold))


def check_reports(file):
    parts, source = data()
    replay = Replay(file, "reports", source)
    results = overview(replay.ask, parts)
    replay.check()
    return replay.items, {key: len(points) for key, points in results.items()}


def outcomes():
    items = verify_extraction(GRAPH / "extract.jsonl")
    graph = Onegin()
    for n in (1, 2):
        r = score_extraction(items, graph, n)
        print("По проход", n, {k: v for k, v in r.items() if k != "extra"})
        print("Число обращений, токены входа и выхода, секунды", costs(items, lambda k: k.endswith("/"+str(n))))
        print("Расхождения", r["extra"])


def cited(answer, sources):
    """Метки в ответе, которых нет в исходных записях. Проверка адреса не проверяет смысла."""
    import re
    valid = set(re.findall(r"\[(F\d+|\d+\.[IVXLCDM]+|\d+\.(?:ПТ|ПО))\]", sources))
    seen = re.findall(r"\[([^\[\]\n]+)\]", answer)
    return seen, [label for label in seen if label not in valid]


def report_links(parts, items, gamma, task):
    # Верхняя граница доступных оснований — исходные материалы групп.
    source = "\n".join(v for k, v in parts.items() if k.startswith("report/"+gamma+"/"))
    return cited(items["reduce/"+task+"/"+gamma]["answer"], source)
if __name__ == "__main__":
    outcomes()

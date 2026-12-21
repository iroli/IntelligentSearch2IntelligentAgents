"""От разметки романа к ранжированию. Хватает стандартной библиотеки Python."""
from collections import Counter, defaultdict, deque
import json
from math import fsum
import re

from ch04 import edges
from retrieval import DATA, analyse, load
from vectors import corpus, dot, inventory, matrix, rank


def extra():
    d, _ = corpus()
    v = matrix("onegin", "onegin-bgem3-extra.npy")
    source = inventory()["onegin"]["extra_questions"]
    assert len(v) == len(source)
    return {qid: (question, rank({k: dot(x, row) for k, row in d.items()}))
            for x, (qid, question) in zip(v, source.items())}


def project(facts, weighted=True):
    result = Counter(tuple(sorted((a, b))) for a, _, b in sorted(facts))
    if not weighted:
        return {pair: 1 for pair in result}
    return result


def modularity(pairs, groups, gamma=1):
    """Неориентированный граф. Петля входит в степень дважды."""
    member = {x: i for i, group in enumerate(groups) for x in group}
    if len(member) != sum(map(len, groups)):
        raise ValueError("Группы должны быть непересекающимися")
    inside, degree = Counter(), Counter()
    for (a, b), w in pairs.items():
        if w < 0 or a not in member or b not in member:
            raise ValueError("Нужен неотрицательный вес и группа для каждой вершины")
        if member[a] == member[b]:
            inside[member[a]] += w
        degree[member[a]] += w
        degree[member[b]] += w
    m = sum(pairs.values())
    if not m:
        raise ValueError("У графа нет рёбер положительного веса")
    return fsum(inside[i]/m - gamma*(degree[i]/(2*m))**2 for i in range(len(groups)))


def pagerank(nodes, pairs, start, alpha=.85, tol=1e-12, limit=2000):
    """Перезапуск в s. Вершина без соседей также возвращает в s."""
    if not 0 <= alpha < 1 or not start or set(start)-set(nodes):
        raise ValueError("Проверьте коэффициент перехода и множество стартов")
    if min(start.values()) < 0 or sum(start.values()) <= 0:
        raise ValueError("Нужно начальное распределение")
    weight = defaultdict(Counter)
    for (a, b), w in pairs.items():
        if a not in nodes or b not in nodes or w < 0:
            raise ValueError("Ошибка в графе")
        weight[a][b] += w
        weight[b][a] += w
    z = {a: sum(weight[a].values()) for a in nodes}
    norm = sum(start.values())
    s = {a: start.get(a, 0)/norm for a in nodes}
    p = s.copy()
    for step in range(1, limit + 1):
        restart = 1-alpha+alpha*fsum(p[a] for a in p if not z[a])
        new = {a: restart*x for a, x in s.items()}
        for a, score in p.items():
            if z[a]:
                for b, w in weight[a].items():
                    new[b] += alpha*score*w/z[a]
        if fsum(abs(p[a]-new[a]) for a in nodes) < tol:
            return new, step
        p = new
    raise ArithmeticError("Не достигнута заданная точность")


def stems(text):
    return set(analyse(text))


class Onegin:
    """В режиме занятия бонус за автора влияет на оценку уже отобранного узла."""
    patterns = [("ответНа", re.compile(r"\bответ\w*\b.*?\bна\b(.+)", re.I)),
                ("привелоК", re.compile(r"\bпривел\w*\b.*?\bк\b(.+)", re.I))]

    def __init__(self):
        source = json.loads((DATA / "graph/onegin.json").read_text(encoding="utf-8"))
        self.nodes = source["nodes"]
        self.groups = source["partitions"]
        self.docs, self.sample, self.weights = load("onegin")
        self.names = {a: [attrs["title"], *attrs["alias"]] for a, attrs in self.nodes.items()}
        self.stems = {a: [stems(name) for name in names] for a, names in self.names.items()}
        self.events = {a for a, x in self.nodes.items()
                       if set(x["types"]) & {"Событие", "Письмо", "Объяснение", "Праздник"}}
        self.facts = set()
        raw = {a: set() for a in self.nodes}
        self.links = {a: set() for a in self.nodes}
        self.aliases = {"5.XLIII": "5.XLII", "5.XLIV": "5.XLII"}
        if "XLIII. XLIV" not in self.docs["5.XLII"]["текст"]:
            raise ValueError("Изменилась нумерация строф пятой главы")
        self.back = {b: set() for b in self.docs}
        for a, p, b in edges():
            if a in self.nodes and b in self.nodes:
                self.facts.add((a, p, b))
            elif p in ("упомянут", "вСтрофах"):
                doc = b.removeprefix("строфа_").replace("_", ".")
                raw[a].add(doc)
                doc = self.aliases.get(doc, doc)
                self.links[a].add(doc)
                self.back[doc].add(a)
        position = {name: i for i, name in enumerate(self.docs)}
        self.raw = {a: sorted(t, key=lambda doc: (position.get(doc, len(position)), doc))
                    for a, t in raw.items()}
        self.links = {a: sorted(linked, key=position.get) for a, linked in self.links.items()}

    def candidates(self, text, events_only=False, authors=True):
        q = stems(text)
        scores = {}
        for entity in self.nodes:
            if events_only and entity not in self.events:
                continue
            best = max((len(q & s)/len(s) for s in self.stems[entity] if s), default=0)
            if best >= .5:
                names = [v for s, p, v in self.facts if s == entity and p == "автор"]
                bonus = .5 if authors and any(q & x for n in names for x in self.stems[n]) else 0
                scores[entity] = round(best + bonus, 2)
        return sorted(scores, key=lambda n: (-scores[n], n)), scores

    def predecessors(self, target, predicate):
        """Обратный обход в ширину. Первый результат — само событие."""
        order = [target]
        visited = {target}
        pending = deque(order)
        while pending:
            here = pending.popleft()
            for a, p, b in sorted(self.facts):
                if p == predicate and b == here and a not in visited:
                    pending.append(a)
                    order.append(a)
                    visited.add(a)
        return order

    def path(self, text, authors=True):
        for relation, pattern in self.patterns:
            m = pattern.search(text)
            if m:
                targets, _ = self.candidates(m[1], events_only=True, authors=authors)
                if targets:
                    if relation == "привелоК":
                        return self.predecessors(targets[0], relation)
                    return sorted(a for a, p, b in self.facts if p == relation and b == targets[0])
        nodes, _ = self.candidates(text, authors=authors)
        return [a for a in nodes if a in self.events] or nodes

    def collect(self, nodes, k=10, raw=False):
        # raw=True воспроизводит исходный подсчёт идентификаторов до получения текста.
        links = self.raw if raw else self.links
        return list(dict.fromkeys(doc for n in nodes for doc in links[n]))[:k]

    def interleave(self, nodes, k=10):
        # Сначала один документ на событие. Если документ уже взят, ищем следующий.
        result = []
        groups = [iter(self.links[n]) for n in nodes]
        while len(result) < k:
            prev = len(result)
            for g in groups:
                doc = next((item for item in g if item not in result), None)
                if doc is not None:
                    result.append(doc)
                    if len(result) == k:
                        break
            if len(result) == prev:
                break
        return result

    def search(self, text, k=10, authors=True):
        return self.collect(self.path(text, authors), k)

    def covered(self, nodes, passages):
        found = {e for b in passages for e in self.back[b]}
        return [a for a in nodes if a in found]

    def ppr(self, nodes, k=10, specific=True, weighted=True, alpha=.85):
        if not nodes:
            return [], {}, 0
        # Узлу без упоминаний задаём знаменатель 1, сохраняя вероятность перехода к соседям.
        start = {a: 1/max(1, len(self.links[a])) if specific else 1 for a in nodes}
        p, steps = pagerank(self.nodes, project(self.facts, weighted), start, alpha)
        scores = {b: fsum(p[a] for a in self.back[b]) for b in self.docs}
        return [sid for sid in rank(scores) if scores[sid] > 0][:k], p, steps

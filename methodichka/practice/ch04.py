"""Пути, соединение, неоднозначная метка и проверка извлечённых связей."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
import re

from ch01 import rows


def edges():
    """Проекция графа романа на пары узлов с именами из onegin#."""
    return {(r["s"], r["p"], r["o"]) for r in rows("onegin_edges.csv")}


def targets(facts, starts, predicate, inverse=False):
    if inverse:
        return {s for s, p, o in facts if p == predicate and o in starts}
    return {o for s, p, o in facts if p == predicate and s in starts}


def plus(facts, start, predicate, inverse=False):
    # При наличии цикла начальная вершина достижима непустым путём.
    seen, frontier = set(), {start}
    while frontier:
        frontier = targets(facts, frontier, predicate, inverse) - seen
        seen.update(frontier)
    return seen


def measures(found, reference):
    tp = len(found & reference)
    return (Fraction(tp, len(found)) if found else None,
            Fraction(tp, len(reference)) if reference else None)


def run():
    facts = edges()
    sister = targets(facts, {"Татьяна"}, "сестра")
    groom = targets(facts, sister, "жених", inverse=True)
    second = targets(facts, groom, "секундант", inverse=True)
    assert (sister, groom, second) == ({"Ольга"}, {"Ленский"}, {"Зарецкий"})
    assert not targets(facts, sister, "жених")
    print("По пути от Татьяны через Ольгу и Ленского найден секундант", *second)
    causes = plus(facts, "гибель_Ленского", "привелоК", inverse=True)
    assert causes == {"именины", "ссора_на_балу", "вызов", "дуэль"}
    cyclic = facts | {("дуэль", "привелоК", "дуэль")}
    assert plus(cyclic, "дуэль", "привелоК") == {"дуэль", "гибель_Ленского"}
    event = targets(facts, {"письмо_Татьяны"}, "ответНа", inverse=True)
    lines = targets(facts, event, "вСтрофах")
    assert lines == {"строфа_4_" + n for n in ("XII", "XIII", "XIV", "XV", "XVI")}
    print("Строфы ответа", *sorted(lines))
    cast = defaultdict(set)
    for s, p, o in facts:
        if p == "участник":
            cast[s].add(o)
    pairs = {pair for names in cast.values() for pair in combinations(sorted(names), 2)}
    assert len(pairs) == 17
    names = Counter(s for s, p, _ in facts if p == "упомянут")
    assert sum(names.values()) == 289 and names["Татьяна"] == 102
    print("Совместное участие даёт 17 пар. Упоминания по строфам", names.most_common())

    docs = rows("onegin_stanzas.csv")
    letters = {r["id"] for r in docs if r["строфа"].startswith("Письмо ")}
    numbered = {r["id"] for r in docs if re.fullmatch("[IVXL]+", r["строфа"])}
    assert letters == {"3.ПТ", "8.ПО"}
    assert len(numbered) == 358 and len(letters | numbered) == len(docs)
    print("Нумерованные записи", len(numbered), "и два письма", *sorted(letters))
    stanzas = [r["текст"].lower() for r in docs]
    counts = [sum(bool(re.search(pattern, stanza)) for stanza in stanzas)
              for pattern in ("письм", "письмо", r"\bписьмо\b")]
    assert counts == [18, 11, 10]
    print("Подстроки «письм», «письмо» и слово «письмо»", *counts)

    # Небольшой опыт с пропуском, неверным значением и неразмеченным именем.
    gold = {("a", 1), ("b", 2), ("c", 3)}
    found = {("a", 1), ("b", 3), ("d", 1)}
    judged = {e for e in found if e[0] in {x for x, _ in gold}}
    assert measures(found, gold) == (Fraction(1, 3), Fraction(1, 3))
    assert measures(judged, gold) == (Fraction(1, 2), Fraction(1, 3))
    assert measures(set(), gold) == (None, 0)
    assert found - judged == {("d", 1)}
    print("Точность на размеченных именах 1/2. Отдельно на проверку", found - judged)

    # Один и тот же набор из двадцати карточек, буквально одинаковые строки.
    sample = rows("extraction.csv")
    for rel, expected in [("учился_на_факультете", (17, 17, 20)),
                          ("родитель", (12, 18, 20)), ("член_организации", (5, 14, 18))]:
        grouped = defaultdict(set)
        for r in sample:
            if r["отношение"] == rel:
                grouped[r["источник"]].add((r["персонаж"], r["объект"]))
        ref, got = grouped["в_графе"], grouped["извлечено"]
        assert (len(ref & got), len(got), len(ref)) == expected
        p, recall = measures(got, ref)
        print(f"{rel}. Строгое сравнение строк, P = {p}, R = {recall}")

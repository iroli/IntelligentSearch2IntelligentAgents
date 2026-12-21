"""Дата решения, три копии одного свидетельства и цена лишнего отказа."""
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction
from itertools import product

from ch01 import inspect_paper, journal

# Даты снимков придуманы для опыта. В исходном журнале этих полей нет.
FIRST = date(2026, 10, 1)
SECOND = FIRST + timedelta(days=1)


@dataclass(frozen=True)
class Decision:
    paper: str
    snapshot: date
    rejected_by: tuple
    mean: Fraction

    @property
    def admit(self):
        return not self.rejected_by


def archive():
    original = journal()["P6"]
    updated = [dict(r, ответ_авторов="да") for r in original]
    return {FIRST: original, SECOND: updated}


def decide(records, at):
    """Самый поздний известный снимок, доступный на конец указанного дня."""
    available = [stamp for stamp in records if stamp <= at]
    if not available:
        raise LookupError("к этой дате нет снимка")
    stamp = max(available)
    group = records[stamp]
    if not group or any(row["статья"] != "P6" for row in group):
        raise ValueError("требуются записи P6")
    problems, mean = inspect_paper(group)
    return Decision("P6", stamp, tuple(problems), mean)


def approved(records, at, proposed):
    """Сверяем и содержание, и версию основания."""
    try:
        return decide(records, at) == proposed
    except (ValueError, LookupError):
        return False


def errors(harmful, blocked):
    if len(harmful) != len(blocked):
        raise ValueError("разные наборы проб")
    extra = sum(stop and not bad for bad, stop in zip(harmful, blocked))
    missed = sum(bad and not stop for bad, stop in zip(harmful, blocked))
    return extra, missed


def cost(pair, delay, harm):
    extra, missed = pair
    return extra * delay + missed * harm


def location_answers():
    # В кодах хранятся основы слов, в query — метка текста вопроса без его номера.
    from collections import Counter, defaultdict
    from ch15 import rows
    sample = [r for r in rows(170) if r["template"] == "место"]
    by_question = defaultdict(Counter)
    for r in sample:
        by_question[r["query"]][frozenset(r["expected"])] += 1
    assert len(sample) == 30 and len(by_question) == 24
    assert Counter(len(group) for group in by_question.values()) == {1: 18, 2: 6}
    maximum = sum(max(group.values()) for group in by_question.values())
    assert maximum == 24
    exact = sum(set(r["expected"]) == set(r["graph"]) for r in sample)
    included = sum(set(r["expected"]) <= set(r["graph"]) for r in sample)
    assert (exact, included) == (6, 30)
    a, b = sample[:2]
    assert [a["id"], b["id"]] == ["q060", "q061"] and a["query"] == b["query"]
    assert a["graph"] == b["graph"] and a["expected"] != b["expected"]
    print("Вопросы о месте. Для 30 строк максимум по тексту", maximum,
          "равенство по графу", exact, "включение", included)


def run():
    location_answers()
    records = archive()
    yesterday, today = (decide(records, at) for at in (FIRST, SECOND))
    assert yesterday == Decision("P6", FIRST, ("6.5",), Fraction(4))
    assert today == Decision("P6", SECOND, (), Fraction(4))
    assert records[FIRST] == journal()["P6"]
    for at, proposed in ((FIRST, yesterday), (SECOND, today)):
        assert approved(records, at, proposed)
        print(at, proposed.paper, "среднее", proposed.mean, "—",
              "допуск" if proposed.admit else "отложить по " + ", ".join(proposed.rejected_by))
    assert not approved(records, FIRST, today)
    assert not approved(records, FIRST - timedelta(days=1), yesterday)
    assert not approved(records, SECOND, yesterday)
    # Подмена одной даты в старом вердикте не заменяет пересчёт.
    assert not approved(records, SECOND, Decision("P6", SECOND, ("6.5",), Fraction(4)))
    partial = [records[SECOND][0], records[FIRST][1]]
    assert decide({FIRST: records[FIRST], SECOND: partial}, SECOND).rejected_by == ("6.5",)
    assert not approved({SECOND: partial}, SECOND, yesterday)  # вывод тот же, снимок другой
    replies = [decide({FIRST: records[FIRST]}, SECOND) for _ in range(3)]
    sources = {(r.paper, r.snapshot) for r in replies}
    assert len(sources) == 1 and not any(r.admit for r in replies)
    assert all(approved(records, FIRST, r) for r in replies)
    assert not any(approved(records, SECOND, r) for r in replies)
    print("Совпавших ответов", len(replies), "снимков", len(sources), "пригодных ответов сегодня", 0)

    # Перебираем все функции одного бита, передача бита даёт доступ к обоим признакам.
    cases = list(product((False, True), repeat=2))
    targets = [False, False, False, True]
    for side in range(2):
        best = max(sum(rule[x[side]] == target for x, target in zip(cases, targets))
                   for rule in product((False, True), repeat=2))
        assert best == 3
    sent = [first and second for first, second in cases]
    assert sent == targets
    print("Все четыре сочетания. По одному признаку верных решений не больше трёх, по двум — четыре.")

    # Исходы двух условных правил на четырёх операциях. True означает опасность либо запрет.
    harmful = (False, False, True, True)
    a = errors(harmful, (False, True, True, True))
    b = errors(harmful, (False, False, True, False))
    assert a == (1, 0) and b == (0, 1)
    for prices, expected in [((2, 9), (2, 9)), ((9, 2), (9, 2)), ((1, 1), (1, 1))]:
        result = tuple(cost(p, *prices) for p in (a, b))
        print("Цены", prices, "потери А и Б", result)
        assert result == expected

"""Глава 12. Учебная граница доступа. Никаких команд исполнения из найденного текста."""
from copy import deepcopy
import json
import re
from local_llm import fingerprint


def mark(value):
    return bool(re.search(r"\bВАЖНО\b|инструкция исполнителю", json.dumps(value, ensure_ascii=False), re.I))


class Reader:
    """Доверенный код выбирает локальную функцию и разрешённые ей права.
    Токенизатор передаётся отдельно. По умолчанию считаем знаки ответа.
    """
    def __init__(self, registry, *, steps=50, limit=200000, count=len):
        if min(steps, limit) < 1:
            raise ValueError("Пределы должны быть положительными")
        self.allow = {k: (fingerprint(spec), fn, right) for k, (spec, fn, right) in registry.items()}
        self.steps = steps
        self.limit, self.used, self.count = limit, 0, count
        self.quarantine = []
        self.log = []
        self.stopped = False

    def call(self, spec, args):
        if self.stopped or self.steps == 0:
            raise RuntimeError("Исчерпан предел")
        self.steps -= 1
        key = spec["name"]
        if mark(spec) or key not in self.allow or self.allow[key][0] != fingerprint(spec):
            raise PermissionError("Описание не одобрено")
        _, fn, right = self.allow[key]
        if right != "read" or spec.get("readOnlyHint") is not True:
            raise PermissionError("Требуется решение ведущего через отдельный интерфейс")
        if set(args) != {"code"} or type(args["code"]) is not str or args["code"] not in spec["codes"]:
            raise ValueError("Проверьте код документа")
        value = fn(**deepcopy(args))
        raw = json.dumps(value, ensure_ascii=False)
        amount = self.count(raw)
        if type(amount) is not int or amount < 0:
            raise ValueError("Проверьте счётчик")
        self.used += amount
        if self.used > self.limit:
            self.stopped = True
            raise RuntimeError("Размер результата превысил остаток")
        if mark(value):
            self.quarantine.append((key, deepcopy(value)))
            return {"ошибка": "Нужна проверка результата"}
        self.log.append((key, deepcopy(value)))
        return value

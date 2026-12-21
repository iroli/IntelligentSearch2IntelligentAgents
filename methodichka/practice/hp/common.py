"""Регистрация инструмента и узкая проверка количественного ответа по его выдаче."""
import re

NAME = "common_chapters"


def register(hp):
    spec = dict(name=NAME, title="Главы с участием двух персонажей",
                description=("Найти главы, где действуют оба персонажа. Простое упоминание не учитывается. "
                             "Пример аргументов — first «Гарри Поттер», second «Добби»."),
                inputSchema=dict(type="object", required=["first", "second"], additionalProperties=False,
                                 properties=dict(first={"type": "string"}, second={"type": "string"},
                                                 trace=hp.TRACE_PROP)),
                outputSchema=dict(type="object", required=["trace", "имена", "число", "главы"],
                                  properties={"trace": {"type": "string"}, "имена": {"type": "array"},
                                              "число": {"type": "integer"}, "главы": {"type": "array"}}),
                annotations=dict(hp.READ_ONLY))

    def common_chapters(first, second, trace=None):
        state = hp.S._load()

        def character(value):
            if not value.strip():
                raise hp.ToolError("Укажите полное имя персонажа")
            # В неоднозначном случае не берём первую догадку распознавателя.
            key = value.replace("_", " ").strip().casefold()
            found = [e for e in state["entities"].values()
                     if e["type"] in ("Персонаж", "Животное")
                     and any(key == title.replace("_", " ").casefold()
                             for title in [e["id"], e["title"]] + e["aliases"])]
            if len(found) != 1:
                raise hp.ToolError("Нужен один персонаж. Уточните имя или укажите идентификатор")
            return found[0]

        a, b = character(first), character(second)
        if a["id"] == b["id"]:
            raise hp.ToolError("Нужны два разных персонажа")
        tr = hp._trace(trace)
        both = set(a["appears_in"]) & set(b["appears_in"])
        chapters = []
        for c in state["chapters"]:   # в порядке романов и глав
            if c["id"] in both:
                chapters.append({"id": c["id"], "название": c["title"],
                                 "источник": c["url"], "правка": c["revid"]})
        body = {"имена": [a["title"], b["title"]], "число": len(chapters), "главы": chapters}
        hp._log(tr, NAME, dict(first=first, second=second), body)
        return dict(trace=tr, **body)

    if NAME in hp.IMPL or NAME in hp.TOOL_BY_NAME:
        raise ValueError("Имя уже занято")
    hp.TOOLS.append(spec)
    hp.TOOL_BY_NAME[NAME] = spec
    hp.IMPL[NAME] = common_chapters
    assert set(hp.IMPL) == set(hp.TOOL_BY_NAME) and len(hp.IMPL) == len(hp.TOOLS)


def check_number(results, answer, notes):
    """Ограниченный формат ответа о количестве. Прочие формулировки требуют проверки."""
    values = [data for name, _, data in results if name == NAME]
    if not values:
        return
    for item in values:
        a, b = map(re.escape, item["имена"])
        m = re.fullmatch(rf"({a} и {b}|{b} и {a}) действуют вместе в (\d+) глав(?:е|ах)\.?", answer.strip())
        if m and int(m[2]) == item["число"] == len(item["главы"]):
            return
    notes.append("Не подтверждены имена и число общих глав в допустимой форме")

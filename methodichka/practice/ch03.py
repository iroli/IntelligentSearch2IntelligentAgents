"""От кандидатов в OWL к решению по проверенному журналу."""
from datetime import date, timedelta
from ch01 import journal, inspect_paper


def classify(group):
    """Аналог двух классов и отчёта для явных записей учебного журнала.

    Имена в этом расчёте однозначны, списки полны, повторов назначений нет.
    Сравните с выполнением настоящих форм в shapes_demo.py.
    """
    candidates, violations, warnings = [], [], []
    for paper, rr in group.items():
        bad_org = [r for r in rr if r["авторы_организация"] == r["рецензент_организация"]]
        delivered = [r for r in rr if r["сдано"]]
        if len(delivered) >= 2 and all(r["ответ_авторов"] == "да" for r in rr) and not bad_org:
            candidates.append(paper)
        if len(delivered) < 2:
            # Сохранена метка файла shapes.ttl для сравнения. Это часть 6.5 по тексту.
            violations.append((paper, None, "6.1"))
        for r in bad_org:
            violations.append((paper, r["рецензент"], "6.2"))
        for r in rr:
            if r["ответ_авторов"] != "да":
                warnings.append((paper, r["рецензент"], "6.5"))
            due = date.fromisoformat(r["назначено"]) + timedelta(days=21)
            if r["сдано"] and date.fromisoformat(r["сдано"]) > due:
                violations.append((paper, r["рецензент"], "6.6"))
    return candidates, violations, warnings


def run():
    group = journal()
    candidates, violations, warnings = classify(group)
    blocked = {p for p, _, _ in violations + warnings}
    admitted = [p for p in candidates if p not in blocked]
    assert candidates == ["P1", "P2", "P5", "P7"]
    assert violations == [("P3", "Rv4", "6.2"), ("P4", None, "6.1"),
                          ("P5", "Rv3", "6.6"), ("P8", None, "6.1")]
    assert warnings == [("P6", "Rv4", "6.5"), ("P6", "Rv5", "6.5"), ("P8", "Rv5", "6.5")]
    assert admitted == [p for p, rr in group.items() if not inspect_paper(rr)[0]]
    print("Кандидаты", candidates, "допуск", admitted)
    print("Нарушения в обозначениях занятия", violations)
    print("Предупреждения", warnings)
    group["P5"][0]["сдано"] = "2026-09-24"
    assert all(p != "P5" for p, _, _ in classify(group)[1])
    group["P5"][0]["сдано"] = "2026-09-25"
    assert ("P5", "Rv3", "6.6") in classify(group)[1]
    group["P4"].append(dict(group["P4"][0], рецензент="Rv7", сдано="", ответ_авторов="",
                            оценка="", шкала=""))
    assert inspect_paper(group["P4"])[0] == ["6.5"]
    assert ("P4", None, "6.1") in classify(group)[1]
    print("Изменённая P4 — два назначения, одна сдача. По положению нарушен только п. 6.5.")

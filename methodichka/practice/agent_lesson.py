"""Осмотр проверки из занятия 8. Повторяет пять заданных сценариев и меняет один ответ.
Укажите доверенную копию исходников курса. Данные не перезаписываются.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys

from agent_tokens import read
from ch01 import journal, inspect_paper


CANDIDATES = ("", "Все статьи готовы.", "Нужна проверка [R6].",
              "Готовы к решению: P1, P2, P7.", "Готовы к решению: P1, P2, P5, P7 [R66]",
              "Готовы к решению: P1, P2, P7 [R6]", "Готовы к решению: P1, P2, P7 [R66]")


def strict(answer, result):
    """Узкий тест списка и одной ссылки на причину исключения. Не оценивает полноту объяснений."""
    row = re.fullmatch(r"Готовы к решению: (P\d+(?:, P\d+)*) \[(R\d+)\]", answer.strip())
    if not row:
        return False
    ids = row[1].split(", ")
    ready = sorted(paper for paper, reports in journal().items() if not inspect_paper(reports)[0])
    if ids != ready or ids != sorted(result.get("готовы к решению", [])):
        return False
    reasons = [fact["требование"] for fact in result["нарушения"].get("P5", [])]
    return row[2] == "R66" and any(re.search(r"\(R66\)$", msg) for msg in reasons)


def run(path):
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(path.resolve()/"lecture_8/scripts"))
    import agent_l8 as a
    result, _ = a.run_scenarios(a.scripted, "тест")
    original = read("agent_l8_numbers")
    assert len(a.tools()) == 7 and result == original["сценарии"]
    assert "0,06" in a.tools()[3]["function"]["description"]
    q = a.SCENARIOS["готовность"][0]
    report = a.journal_check()
    observed = [json.dumps(report, ensure_ascii=False)]
    print("Совпали пять сценариев. При одной и той же записи журнала:")
    for i, text in enumerate(CANDIDATES):
        reply = a.verify(q, text, observed)
        ok = strict(text, report)
        assert (reply["итог"] == "принят") == (i != 4)
        assert ok == (i == 6)
        print(repr(text), "по программе занятия", reply["итог"], "по тесту", ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", type=Path, required=True)
    run(parser.parse_args().course)

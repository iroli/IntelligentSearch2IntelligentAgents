"""Один новый маршрут агента. По умолчанию отказываемся от ответа без подтверждения."""
import json
import re
import hp_search as search


SKILL = {"tool": "get_entity", "property": "преподаёт"}
REFUSE = "В данных ответа нет."


def lesson(host, memory, question):
    """Три контрольных случая. Инструменты из памяти никогда не исполняются как код."""
    prompt = re.fullmatch(r"Какой предмет преподавала? в Хогвартсе (.+)\?", question.strip())
    fast, learn, answer = False, False, REFUSE
    if prompt:
        name = prompt[1]
        fast = memory.skill("предмет") == SKILL
        fields = {"name": name}
        documents = []
        if not fast:
            batch = host.call("hp__search", dict(query=question, mode="words", k=5))
            if not batch.get("trace"):
                return {"итог": "отклонён", "навык": False}
            fields["trace"] = batch["trace"]
            documents = batch.get("результаты", [])
        card = host.call("hp__get_entity", fields)
        trace = card.get("trace")
        subjects = card.get("факты", {}).get("преподаёт", [])
        if card.get("название") == name and len(subjects) == 1 and card.get("источник"):
            value = subjects[0]
            forms = search._load()["pipe"]
            ref = next((d["фрагмент"] for d in documents if d["источник"] == card["источник"]
                        and set(forms(value)) <= set(forms(d["текст"]))), None)
            if fast or ref:
                answer = f"{name} — {value}" + (f" [{ref}]." if ref else ".")
                learn = not fast
    else:
        query = re.sub(r"Альбуса Дамблдора", "профессора Дамблдора", question)
        batch = host.call("hp__search", dict(query=query, mode="words", k=5))
        trace = batch.get("trace")
        if question == "Кто убил Альбуса Дамблдора?":
            # Переносить на другие глаголы без проверки управления нельзя.
            for d in batch.get("результаты", []):
                m = re.search(r"\b([А-ЯЁ][а-яё]+) убил профессора Дамблдора\b", d["текст"])
                if m:
                    answer = f"{m[1]} убил профессора Дамблдора [{d['фрагмент']}]."
                    break
    if not trace:
        return {"итог": "отклонён", "навык": fast}
    checked = host.call("hp__verify_answer", dict(trace=trace, answer=answer))
    status = checked.get("итог", "отклонён")
    if checked.get("trace") != trace or (status, answer == REFUSE) not in {
            ("принят", False), ("отказ", True)}:
        return {"итог": "отклонён", "навык": fast}
    if status == "принят" and learn:
        memory.write(json.dumps(SKILL, ensure_ascii=False), kind="навык",
                     source="проверенный ответ", key="навык:предмет")
    return {"итог": status, "ответ": answer, "навык": fast, "trace": trace}

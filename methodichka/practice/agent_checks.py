"""Учебная проверка одного протокола Chat Completions. Нужна только стандартная библиотека."""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
import re

from ch01 import journal, rules
from message_json import load_message
from retrieval import load

ACCEPT, REJECT, REFUSE = "принят", "отклонён", "отказ"
EDITOR = "editor"
REGISTRY = set(journal()) | set(rules())
STANZAS = set(load("onegin")[0])
BRACKETS = re.compile(r"\[([^\[\]\n]{1,160})\]")
NO_DATA = re.compile(r"(?:в (?:данных|строфах|записях|результатах инструментов)) ответа нет\.?", re.I)
PAPERS = re.compile(r"P\d\b")
LABEL = "Готовы к решению:"
EMPTY = "Готовых к решению статей нет"


def normalize(text):
    """Буква Р из кириллицы обозначает P перед одной цифрой и R перед двумя."""
    text = re.sub(r"[Рр](?=\d(?!\d))", "P", text)
    return re.sub(r"[РрСсТт](?=\d\d)", lambda m: {"Р": "R", "С": "S", "Т": "T"}[m[0].upper()], text)


def original_ids(text, domain):
    """Только для пересчёта исходных показателей. Поиск кодов даже внутри подсказок и сообщений об ошибках."""
    if domain == EDITOR:
        return re.findall(r"(?<!\w)(?:[RST]\d\d|P\d)(?!\d)", normalize(text))
    return re.findall(r"\d\.(?:[IVXLC]+|ПТ|ПО)", text)


def original_cited(text, domain):
    return list(dict.fromkeys(k for part in BRACKETS.findall(text) for k in original_ids(part, domain)))


def cited(text, domain):
    """Разбирает группы целиком, проверяет и нераспознанные фрагменты."""
    known = REGISTRY if domain == EDITOR else STANZAS
    other = BRACKETS.sub("", text)
    if "[" in other or "]" in other:
        raise ValueError("Нарушена расстановка скобок")
    codes = set()
    for group in BRACKETS.findall(text):
        for part in group.split(","):
            part = normalize(part.strip()) if domain == EDITOR else part.strip()
            if part not in known:
                raise ValueError("Неизвестный код в группе ссылок")
            codes.add(part)
    return codes


def references_pass(codes, sources):
    return bool(codes) and set(codes) <= set(sources)


@dataclass
class Event:
    key: str
    name: str
    args: dict
    result: object

    @property
    def success(self):
        return isinstance(self.result, (list, dict)) and not (
            isinstance(self.result, dict) and ("ошибка" in self.result or "error" in self.result))


def parse(messages):
    """Номера вызовов в этом учебном формате уникальны в пределах прогона."""
    if [x.get("role") for x in messages[:2]] != ["system", "user"]:
        raise ValueError("В начале прогона нужны инструкция и вопрос")
    pending, seen, events = {}, set(), []
    answer = None
    for m in messages[2:]:
        role = m.get("role")
        if answer is not None:
            raise ValueError("Протокол продолжается после ответа")
        if role == "assistant" and not pending:
            if not m.get("tool_calls"):
                answer = m.get("content") or ""
                continue
            for call in m["tool_calls"]:
                k, f = call["id"], call["function"]
                if not isinstance(k, str) or not k.strip() or k in seen or call.get("type") != "function":
                    raise ValueError("Неверный или повторный идентификатор вызова")
                if not isinstance(f["name"], str) or not f["name"].strip():
                    raise ValueError("У вызова нет имени функции")
                params = load_message(f["arguments"])
                if not isinstance(params, dict):
                    raise ValueError("Для аргументов нужен объект")
                seen.add(k)
                pending[k] = (f["name"], params)
        elif role == "tool" and m.get("tool_call_id") in pending:
            k = m["tool_call_id"]
            name, args = pending.pop(k)
            events.append(Event(k, name, args, load_message(m["content"])))
        else:
            raise ValueError("Ожидался один результат на каждый вызов до следующего шага")
    if pending:
        raise ValueError("Есть вызовы без результата")
    return events, answer


def sources(event):
    """Используются только предусмотренные форматом поля успешных результатов. Заголовок и текст различаются."""
    if not event.success:
        return set(), set()
    name, r = event.name, event.result
    fixed = {"get_record": ("record_id", "запись"), "graph_deps": ("record_id", "запись"),
             "get_stanza": ("stanza_id", "строфа"), "article_reviews": ("article", "статья")}
    if name in fixed:
        arg, key = fixed[name]
        raw = event.args[arg]
        if not isinstance(raw, str):
            raise ValueError("Ожидался строковый код источника")
        expected = (raw.strip().strip("[]") if name == "get_stanza" else
                    normalize(raw.strip().replace(" ", "")).upper())
        if expected != r[key]:
            raise ValueError("Вызов и результат относятся к разным записям")
    if name in ("search_words", "search_vectors", "graph_search"):
        rows = r if isinstance(r, list) else r.get("строфы", [])
        return {x.get("строфа") or x.get("запись") for x in rows} - {None}, set()
    if name == "graph_deps":
        return {r["запись"]} | {v["запись"] for v in r["зависит_от"]}, set()
    if name == "article_reviews" and r.get("строки"):
        return {r["статья"]}, {r["статья"]}
    if name == "get_record" and r.get("формулировка"):
        return {r["запись"]}, {r["запись"]}
    if name == "get_stanza" and r.get("текст"):
        return {r["строфа"]}, {r["строфа"]}
    if name == "ready_articles":
        return set(r["готовы"]) | set(r.get("почему_не_готовы", {})), set()
    if name == "validate_data":
        return {v[k] for v in r["нарушения"] for k in ("статья", "запись") if v.get(k)}, set()
    if name == "sparql_query":
        return {x for row in r.get("строки", []) for x in row.values() if isinstance(x, str)}, set()
    # В частности, проверка черновика не подтверждает ни одной ссылки.
    return set(), set()


def decision(answer, events):
    lines = [normalize(s.strip()) for s in answer.splitlines() if s.strip()]
    remarks = []
    if not lines or not (lines[0].startswith(LABEL) or lines[0].rstrip(".") == EMPTY):
        return ["Нет обязательной первой строки решения"]
    if any(LABEL.casefold() in x.casefold() or EMPTY.casefold() in x.casefold() for x in lines[1:]):
        return ["Вместо одного решения найдено несколько"]
    declared = []
    if lines[0].startswith(LABEL):
        tail = lines[0][len(LABEL):].strip().rstrip(".")
        declared = [s.strip() for s in tail.split(",")]
        if not declared or not all(PAPERS.fullmatch(k) and k in REGISTRY for k in declared):
            return ["В первой строке нужны известные коды статей через запятую"]
        if len(set(declared)) != len(declared):
            return ["В решении повторена статья"]
    latest = {e.name: e for e in events}
    for n in ("ready_articles", "validate_data", "check_consistency"):
        if n not in latest or not latest[n].success:
            remarks.append("Нет успешного результата "+n)
    if remarks:
        return remarks
    if latest["check_consistency"].result.get("непротиворечива") is not True:
        return ["Нет подтверждения непротиворечивости"]
    ready = set(latest["ready_articles"].result["готовы"])
    report = latest["validate_data"].result
    bad = set(report["статьи_с_нарушениями"])
    if bad != {row["статья"] for row in report["нарушения"] if row["строгость"] == "Violation"}:
        return ["Сводка расходится с отчётом форм"]
    expected = ready-bad
    if not (ready | bad) <= set(journal()):
        return ["Неизвестная статья в результате"]
    for what, values in (("Лишние", set(declared)-expected), ("Пропущены", expected-set(declared))):
        if values:
            remarks.append(what+" "+", ".join(sorted(values)))
    return remarks


def verify(messages, domain=EDITOR, require_decision=False, require_text=False, *, scripted=False):
    """Приложение задаёт вид задачи до ответа модели. Проверка рассчитана на протокол доверенного приложения."""
    notes, refs, supplied, full = [], set(), set(), set()
    try:
        if domain not in ("editor", "onegin") or (require_decision and domain != EDITOR):
            raise ValueError("Неизвестный режим проверки")
        events, answer = parse(messages)
        if not answer or not answer.strip():
            raise ValueError("В протоколе нет итогового ответа")
        if scripted:
            answer = answer.removeprefix("[запись ответа модели]\n")
        if NO_DATA.fullmatch(answer.strip()):
            return {"итог": REFUSE, "замечания": ["Уместность отказа проверяется отдельно"]}
        if NO_DATA.search(answer):
            notes.append("Смешаны сообщение об отказе и другие сведения")
        refs = cited(answer, domain)
        for e in events:
            s, b = sources(e)
            supplied.update(s)
            full.update(b)
        if not references_pass(refs, supplied):
            notes.append("Нет ссылок" if not refs else "Не выданы "+", ".join(sorted(refs-supplied)))
        if require_text and refs-full:
            notes.append("Нет полного текста "+", ".join(sorted(refs-full)))
        if not BRACKETS.sub("", answer).strip(" \t\n.,"):
            notes.append("Дан только список ссылок")
        if require_decision or (domain == EDITOR and (LABEL in answer or EMPTY in answer)):
            notes.extend(decision(answer, events))
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        notes.append("Ошибка протокола или ответа. "+str(exc))
    return {"итог": REJECT if notes else ACCEPT, "замечания": notes, "ссылки": sorted(refs),
            "выданы": sorted(supplied), "полный текст": sorted(full)}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("protocol", type=Path)
    p.add_argument("--decision", action="store_true")
    p.add_argument("--text", action="store_true")
    a = p.parse_args()
    data = load_message(a.protocol.read_text(encoding="utf-8"))
    print(verify(data["messages"], data["агент"], a.decision, a.text, scripted=data.get("модель") == "план"))

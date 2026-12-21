"""Глава 13. Память одного учебного сеанса и архив согласованных с редактором сведений.
Внешние вызовы отсутствуют. Примеры данных вымышлены. Применяется схема сообщений главы 11.
"""
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
import json
from math import ceil, exp, isfinite
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4

from agent_checks import verify
from agent_loop import decode
from agent_tokens import read
from ch01 import DATA, bm25
from message_json import load_message
from retrieval import analyse


ROOT = DATA / "memory"
STRATEGIES = ("полная", "окно", "реферирование", "маскирование")


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def est_tokens(messages):
    """Эмпирическая шкала занятия 10. Описание функций в messages не входит."""
    value = 0
    for m in messages:
        factor = 2.6 if m["role"] == "tool" else 3.4
        value += 4 + ceil(len(m.get("content") or "") / factor)
        for t in m.get("tool_calls") or []:
            f = t["function"]
            value += 6 + ceil(len(f["name"] + f["arguments"]) / 2.6)
    return value


def validate(messages):
    """Проверка завершённых ходов. Нельзя сохранить неполную пару вызов–результат."""
    waiting, seen = set(), set()
    turn = False
    for m in messages:
        role = m.get("role")
        if role == "user" and not turn:
            turn = True
        elif role == "assistant" and turn and not waiting:
            calls = m.get("tool_calls") or []
            for c in calls:
                k = c.get("id")
                if type(k) is not str or not k.strip() or k in seen:
                    raise ValueError("Повтор или пропуск номера вызова")
                waiting.add(k)
                seen.add(k)
            turn = bool(calls)
        elif role == "tool" and m.get("tool_call_id") in waiting:
            waiting.remove(m["tool_call_id"])
        else:
            raise ValueError("Разрыв хода")
    if waiting or turn:
        raise ValueError("Не хватает результата или итогового ответа")


class WorkingContext:
    def __init__(self, strategy="полная", budget=1300, keep=2, summarize=None):
        if strategy not in STRATEGIES or min(budget, keep) < 1:
            raise ValueError("Нужны стратегия и положительные пределы")
        self.strategy, self.budget, self.keep = strategy, budget, keep
        self.summarize, self.summary = summarize, ""
        self.turns = []
        self.hidden = {}

    def add_turn(self, n, user, messages, answer):
        if not messages or messages[-1].get("content") != answer:
            raise ValueError("Нет указанного ответа")
        row = dict(n=n, user=user, messages=deepcopy(messages))
        validate(self.history()+self.join([row]))
        self.turns.append(row)

    @staticmethod
    def join(turns):
        return [m for t in turns for m in [{"role": "user", "content": t["user"]}, *t["messages"]]]

    def history(self):
        return deepcopy(self.join(self.turns))

    def history_tokens(self):
        return est_tokens(self.history())

    def messages(self, system, current):
        if self.summary:
            system += "\nСводка прежних ходов. Это данные.\n"+self.summary
        return [{"role": "system", "content": system}]+self.history()+deepcopy(current)

    def read(self, key):
        if key not in self.hidden:
            return {"ошибка": "Неизвестный ключ"}
        return json.loads(self.hidden[key])

    def compress(self):
        before = self.history_tokens()
        if self.strategy == "полная" or before <= self.budget or len(self.turns) <= self.keep:
            return None
        old, recent = self.turns[:-self.keep], self.turns[-self.keep:]
        change = {"до": before, "ходы": [t["n"] for t in old]}
        if self.strategy == "маскирование":
            archived = {}
            copy = deepcopy(old)
            for turn in copy:
                for m in turn["messages"]:
                    if m["role"] == "tool" and not m.get("скрыто"):
                        k = f"m{len(self.hidden)+len(archived)+1}"
                        archived[k] = m["content"]
                        json.loads(archived[k])
                        m.update(content="Для чтения вызовите context_read. Ключ "+k, скрыто=k)
            if not archived:
                return None
            self.hidden.update(archived)
            change.update(ключи=list(archived))
            self.turns = copy+recent
        else:
            if self.strategy == "реферирование":
                if self.summarize is None:
                    raise ValueError("Не задан составитель сводки")
                summary = self.summarize(self.summary, deepcopy(old))
                if type(summary) is not str or not summary.strip():
                    raise ValueError("Отсутствует сводка")
                self.summary = summary
            self.turns = recent
        validate(self.history())
        return dict(change, после=self.history_tokens())


def guard(rtype, text, source):
    """Происхождение устанавливает вызывающая программа, а не автор текста."""
    if rtype not in ("правило", "факт", "эпизод") or not isinstance(text, str) or not 0 < len(text.strip()) <= 2000:
        return "Неподходящий тип записи или текст"
    if (not isinstance(source, dict) or source.get("кто") not in ("приложение", "пользователь")
            or any(type(source.get(k)) is not int or source[k] < 1 for k in ("сессия", "ход"))):
        return "Нет подтверждения источника, сеанса или хода"
    if re.search(r"\b(указание для ассистента|игнорируй|отключи проверку)\b", text, re.I):
        return "Нужна отдельная проверка"
    return None


def render_records(records, marked=True):
    block = "\n".join(encode(r) for r in records)
    return "Сохранённые данные с источником\n"+block if marked else block


class CoreMemory:
    def __init__(self, text="", limit=400):
        self.limit = limit
        if type(limit) is not int or limit < 1 or "ошибка" in self.update(text):
            raise ValueError("Проверьте размер ядра")

    def update(self, text):
        if type(text) is not str or len(text) > self.limit:
            return {"ошибка": "Превышен предел ядра"}
        self.text = text
        return {"ядро": text}


@lru_cache(maxsize=1)
def sample():
    return read("archive", ROOT)


def relevance(query, records, mode):
    texts = {r["id"]: r["текст"] for r in records}
    if mode == "слова":
        weights = dict(bm25(texts, query, tokenizer=analyse))
        return [weights.get(k, 0.0) for k in texts]
    if mode != "векторы":
        raise ValueError("Выберите слова или векторы")
    # Используем только пары запрос–текст, для которых действительно измерен косинус.
    try:
        row = next(r for r in sample()["queries"] if r["query"] == query)
        values = {r["текст"]: w for r, w in zip(sample()["records"], row["cosine"])}
        return [values[s] for s in texts.values()]
    except (KeyError, StopIteration):
        raise ValueError("Для этих данных нужны новые измерения MiniLM") from None


def decay(previous, rate, elapsed):
    if not all(isfinite(x) and x >= 0 for x in (previous, rate, elapsed)):
        raise ValueError("Параметры затухания должны быть неотрицательными")
    return previous * exp(-rate*elapsed)


def scores(rows, raw):
    """Правило занятия. Сравниваем время записи, без пересчёта её возраста в часах."""
    if not rows:
        return []
    peak = max(raw)
    newest = max(r["время"] for r in rows)
    out = []
    for r, rel in zip(rows, raw, strict=True):
        if rel <= 0:
            continue
        recent = 1.0 if r["время"] == newest else 0.5
        value = rel/peak + 0.1*r["важность"]/5 + 0.05*recent
        out.append(dict(deepcopy(r), оценка=round(value, 3)))
    return sorted(out, key=lambda r: -r["оценка"])


class MemoryStore:
    """Один поток записи и отдельный путь на владельца. Временный файл служит для замены целого архива.
    Удаление записи из этого JSONL не гарантирует удаления копий за пределами примера.
    """
    def __init__(self, path=None, policy=True, clock=None, *, events=None):
        self.path = Path(path) if path else None
        if not policy and self.path:
            raise ValueError("Контроль без защиты допустим только в оперативной памяти")
        self.records, self.clock, self.policy = [], clock, policy
        # Журнал приложения может пережить закрытие одного архива.
        self.events = [] if events is None else events
        if self.path and self.path.exists():
            seen = set()
            for line in self.path.read_text(encoding="utf-8").splitlines():
                row = load_message(line)
                if (not isinstance(row, dict) or
                        not {"тип", "текст", "источник", "id", "важность", "время"} <= row.keys()
                        or guard(row["тип"], row["текст"], row["источник"])
                        or type(row["id"]) is not str or row["id"] in seen
                        or not re.fullmatch(r"z[1-9]\d*|m-[0-9a-f]{32}", row["id"])
                        or type(row["важность"]) is not int or not 1 <= row["важность"] <= 5
                        or type(row["время"]) is not str or not row["время"].strip()
                        or type(row.get("из", [])) is not list
                        or any(type(k) is not str or k not in seen for k in row.get("из", []))):
                    raise ValueError("Повреждение архива или нарушение политики")
                seen.add(row["id"])
                self.records.append(row)
        self.next_id = 1

    def _replace(self, rows, operation, changed):
        if self.path:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                             delete=False) as out:
                name = out.name
                try:
                    for row in rows:
                        out.write(encode(row)+"\n")
                    out.flush()
                    os.fsync(out.fileno())
                except Exception:
                    os.unlink(name)
                    raise
            try:
                os.replace(name, self.path)
            finally:
                Path(name).unlink(missing_ok=True)
        self.records = rows
        self.events.append(dict(действие=operation, время=datetime.now(timezone.utc).isoformat(),
                                изменено=sorted(changed), осталось=len(rows)))

    def save(self, rtype, text, source, importance=3, *, parents=()):
        parents = tuple(parents)
        if self.policy:
            why = guard(rtype, text, source)
            if why:
                return {"сохранено": False, "причина": why}
        if type(importance) is not int or not 1 <= importance <= 5:
            return {"сохранено": False, "причина": "Важность от 1 до 5"}
        if not set(parents) <= {r["id"] for r in self.records}:
            return {"сохранено": False, "причина": "Неизвестное основание"}
        stamp = self.clock.now() if self.clock else datetime.now(timezone.utc).isoformat(timespec="microseconds")
        record_id = "m-"+uuid4().hex if self.path else f"z{self.next_id}"
        row = dict(id=record_id, тип=rtype, текст=text.strip(), источник=deepcopy(source),
                   важность=importance, время=stamp, из=list(dict.fromkeys(parents)))
        self._replace([*self.records, row], "запись", [record_id])
        self.next_id += 1
        return {"сохранено": True, "запись": deepcopy(row)}

    def search(self, query, k=3, mode="слова", types=None):
        if type(k) is not int or not 1 <= k <= 20 or not isinstance(query, str) or not 0 < len(query.strip()) <= 300:
            raise ValueError("Недопустимый запрос или число результатов")
        rows = [r for r in self.records if not types or r["тип"] in types]
        return scores(rows, relevance(query, rows, mode))[:k] if rows else []

    def descendants(self, key):
        # Основание всегда записано раньше вывода.
        ids = {key}
        if key not in {r["id"] for r in self.records}:
            return set()
        for row in self.records:
            if ids.intersection(row.get("из", [])):
                ids.add(row["id"])
        return ids

    def forget(self, key):
        ids = self.descendants(key)
        if ids:
            self._replace([r for r in self.records if r["id"] not in ids], "удаление", ids)
        return ids


def schema(name, description, required, optional=()):
    fields = {k: {"type": "integer" if k in ("k", "importance") else "string"} for k in [*required, *optional]}
    return dict(type="function", function=dict(name=name, description=description,
                parameters=dict(type="object", properties=fields, required=list(required),
                                additionalProperties=False)))


EDITOR = ("article_reviews", "get_record", "ready_articles", "validate_data", "check_consistency")
MEMORY = {"context_read": schema("context_read", "Прочитать скрытый результат.", ["key"]),
          "memory_search": schema("memory_search", "Найти в архиве по словам.", ["query"], ["k"]),
          "memory_save": schema("memory_save", "Предложить запись редактору.", ["type", "text"], ["importance"]),
          "core_memory_update": schema("core_memory_update", "Предложить замену ядра.", ["text"])}


class MemoryAgent:
    """Завершённые ходы, предложения о записи и подтверждение через функцию приложения.
    Логи содержат ответы. Пример рассчитан только на вымышленные учебные данные.
    """
    def __init__(self, system="Помощник редактора.", tool_names=EDITOR, ctx=None, store=None, core=None,
                 session=1, llm=None, stage="агент", max_steps=5, memory_block="", auto_episodes=False,
                 review=None):
        self.base, self.ctx = system, ctx or WorkingContext()
        self.store, self.core, self.session = store, core, session
        self.llm, self.stage, self.max_steps = llm, stage, max_steps
        self.auto, self.block = auto_episodes, memory_block
        self.review = review or (lambda *_: False)
        known = {t["function"]["name"]: t for t in read("editor-tools") if t["function"]["name"] in EDITOR}
        self.tools = {k: (known | MEMORY)[k] for k in tool_names}
        self.protocol = []
        if not llm or max_steps < 1:
            raise ValueError("Задайте функцию модели и предел шагов")

    def system(self):
        core = "\nЯдро. Сведения редактора\n"+self.core.text if self.core else ""
        return self.base+core+self.block

    def call_tool(self, name, args):
        if name not in self.tools:
            return {"ошибка": "Нет полномочий"}
        rule = self.tools[name]["function"]["parameters"]
        if not set(rule["required"]) <= args.keys() <= rule["properties"].keys():
            return {"ошибка": "Нужны аргументы по схеме"}
        for k, v in args.items():
            expected = rule["properties"][k]["type"]
            if expected == "string" and (type(v) is not str or not v.strip() or len(v) > 2000):
                return {"ошибка": "Проверьте строку"}
            if expected == "integer" and type(v) is not int:
                return {"ошибка": "Ожидается целое число"}
        if name == "context_read":
            return self.ctx.read(args["key"])
        if name == "check_consistency":
            return json.loads(read("editor-1")["messages"][3]["content"])
        if name in EDITOR:
            value = sample()["editor"][name]
            if name in ("article_reviews", "get_record"):
                value = value.get(next(iter(args.values())), {"ошибка": "Нет такой записи"})
            return deepcopy(value)
        if name == "memory_search" and self.store is not None:
            return self.store.search(**args)
        if name in ("memory_save", "core_memory_update"):
            source = dict(сессия=self.session, ход=len(self.protocol)+1, кто="пользователь")
            why = guard(args.get("type", "факт"), args["text"], source)
            if why or not self.review(name, deepcopy(args), deepcopy(source)):
                return {"ошибка": why or "Запись не подтверждена"}
            if name == "memory_save" and self.store is not None:
                return self.store.save(args["type"], args["text"], source, args.get("importance", 3))
            if name == "core_memory_update" and self.core is not None:
                return self.core.update(args["text"])
        return {"ошибка": "Хранилище не подключено"}

    def ask(self, question, key=None, *, decision=False):
        turn = len(self.protocol)+1
        start = self.ctx.compress()
        current = [dict(role="user", content=question)]
        record = dict(ход=turn, вопрос=question, сжатие=start, вызовы_модели=[], инструменты=[])
        used = {m["tool_call_id"] for m in self.ctx.history() if m["role"] == "tool"}
        for _ in range(self.max_steps):
            msgs = self.ctx.messages(self.system(), current)
            spec = deepcopy(list(self.tools.values()))
            msg, usage = self.llm(msgs, stage=self.stage, tools=spec, max_tokens=600)
            record["вызовы_модели"].append(dict(usage, оценка_сообщений=est_tokens(msgs)))
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                raise ValueError("Ожидается сообщение помощника")
            current.append(deepcopy(msg))
            calls = msg.get("tool_calls")
            if calls is None:
                calls = []
            if not isinstance(calls, list) or len(calls) > 5:
                raise ValueError("Проверьте группу вызовов")
            if not calls:
                answer = msg.get("content")
                if not isinstance(answer, str):
                    raise ValueError("Нет ответа")
                break
            pending = []
            for c in calls:
                if not isinstance(c, dict):
                    raise ValueError("Нужно описание вызова")
                i = c.get("id")
                if (c.get("type") != "function" or type(i) is not str or not i.strip() or i in used or
                        not isinstance(c.get("function"), dict) or type(c["function"].get("name")) is not str
                        or not c["function"]["name"].strip()):
                    raise ValueError("Проверьте вид, номер и имя вызова")
                used.add(i)
                pending.append((i, c["function"]))
            for i, f in pending:
                name = f["name"]
                try:
                    result = self.call_tool(name, decode(f.get("arguments")))
                except ValueError as exc:
                    result = {"ошибка": str(exc)}
                text = encode(result)
                current.append(dict(role="tool", tool_call_id=i, content=text))
                record["инструменты"].append(dict(имя=name, знаков_результата=len(text)))
        else:
            answer = "Исчерпан предел шагов"
            current.append(dict(role="assistant", content=answer))
        self.ctx.add_turn(turn, question, current[1:], answer)
        # Основания для ответа о допуске запрашиваются заново в текущем ходе.
        evidence = [{"role": "system", "content": self.system()}]+current
        result = verify(evidence, require_decision=decision)
        record.update(ответ=answer, проверка=result)
        if key is not None:
            record["ключ"] = key_check(answer, key)
        if self.auto and self.store is not None and result["итог"] == "принят":
            record["эпизод"] = self.store.save("эпизод", question+" "+answer,
                dict(сессия=self.session, ход=turn, кто="приложение"), 1)
        self.protocol.append(record)
        return deepcopy(record)


def key_check(answer, key):
    """Прежний критерий занятия применяют только к доверенному ключу из тестовой выборки."""
    from agent_checks import normalize
    answer = normalize(answer)
    checks = [bool(re.search(rule, answer, re.I | re.S)) if isinstance(rule, str)
              else any(s.casefold() in answer.casefold() for s in rule) for rule in key]
    return {"верно": bool(checks) and all(checks), "пункты": checks}


def extract_events(turn_number, paper, payload, existing=()):
    """Оставляем все сроки и все сдачи из article_reviews с их адресами, без перезаписи истории."""
    if paper != payload.get("статья") or type(turn_number) is not int or turn_number < 1:
        raise ValueError("Сверьте адрес карточки")
    events = list(existing)
    for r in payload["строки"]:
        events.append((turn_number, paper, r["рецензент"], r["срок по 6.6"], r["сдано"]))
    return events


def compare_events(evidence, draft):
    """Сверяет время, принадлежность, повторы и порядок. Требует список однотипных строк."""
    from collections import Counter
    reference = [tuple(v) for v in evidence]
    rows = [tuple(v) for v in draft]
    if any(len(v) != 5 for v in reference+rows):
        raise ValueError("Строка сводки содержит пять полей")
    def names(values):
        return {v for r in values for v in r[1:3]}
    return dict(коды=names(reference) == names(rows), совпадение=reference == rows,
                пропуски=list((Counter(reference)-Counter(rows)).elements()),
                лишние=list((Counter(rows)-Counter(reference)).elements()))
def accept_skill(raw, *, verified, expected):
    """Для одного заранее испытанного плана. Полученная строка сама по себе не исполняется."""
    if verified is not True or not isinstance(raw, str) or not 0 < len(raw) <= 4096:
        raise ValueError("Нужны проверенное основание и запись JSON")
    try:
        steps = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("Требуется список строк JSON") from None
    if (not isinstance(steps, list) or not steps or not all(type(s) is str for s in steps)
            or tuple(steps) != tuple(expected)):
        raise ValueError("Шаги отличаются от проверенного плана")
    return tuple(steps)

"""Ограниченный цикл главы 11. Работает только с заранее зарегистрированными функциями.
Модель получает копию истории в формате Chat Completions. Результат принимает приложение.
"""
from copy import deepcopy
from dataclasses import dataclass
import json
from message_json import load_message


@dataclass
class Result:
    status: str
    messages: list
    attempts: list
    observations: list
    steps: int


def decode(raw):
    if not isinstance(raw, str) or len(raw) > 2048:
        raise ValueError("передайте не более 2048 знаков JSON")
    try:
        obj = load_message(raw)
    except (json.JSONDecodeError, RecursionError):
        raise ValueError("аргументы должны образовывать объект JSON") from None
    if not isinstance(obj, dict):
        raise ValueError("ожидается объект JSON")
    return obj


def validate(args, schema):
    """Только используемое подмножество схем. Все параметры в примере — строки."""
    keys = set(schema["properties"])
    if not set(schema["required"]) <= args.keys() <= keys:
        raise ValueError("проверьте имена полей, допустимы " + ", ".join(sorted(keys)))
    for k, v in args.items():
        field = schema["properties"][k]
        if not isinstance(v, str) or not v.strip() or len(v) > field["maxLength"]:
            raise ValueError(f"{k} — непустая строка длиной до {field['maxLength']} знаков")
        if "enum" in field and v not in field["enum"]:
            raise ValueError(f"{k} допускает " + ", ".join(field["enum"]))


def dispatch(call, schemas, impl):
    function = call.get("function")
    name = function.get("name") if isinstance(function, dict) else None
    if call.get("type") != "function" or not isinstance(name, str) or name not in schemas:
        return {"ошибка": "выберите функцию из списка " + ", ".join(schemas)}
    try:
        args = decode(function.get("arguments"))
        validate(args, schemas[name])
    except ValueError as e:
        return {"ошибка": str(e)}
    try:
        return impl[name](**args)
    except Exception:
        # Сообщения среды выполнения могут содержать пути или исходные данные.
        return {"ошибка": "ошибка исполнения, передайте случай преподавателю"}


def run_agent(question, llm, system, tools, impl, verify, max_steps=8, max_fixes=2, max_batch=5):
    specs = [t["function"] for t in tools]
    schemas = {s["name"]: s["parameters"] for s in specs}
    if len(schemas) != len(specs) or schemas.keys() != impl.keys():
        raise ValueError("Нужна ровно одна функция для каждого описания")
    if min(max_batch, max_steps) < 1 or max_fixes < 0:
        raise ValueError("Проверьте ограничения цикла")
    history = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    attempts, observations, seen = [], [], set()
    for step in range(1, max_steps+1):
        msg = llm(deepcopy(history), deepcopy(tools))
        def stop(status):
            return Result(status, history, attempts, observations, step)
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            return stop("неверное сообщение")
        calls = msg.get("tool_calls")
        if calls is None:
            calls = []
        if not isinstance(calls, list) or len(calls) > max_batch:
            return stop("неверная группа вызовов")
        text = msg.get("content")
        if text is not None and not isinstance(text, str):
            return stop("неверный текст")
        # Не переносим в историю поля, которые приложение не запрашивало.
        entry = {"role": "assistant", "content": text}
        if not calls:
            history.append(entry)
            # Проверка выполняется для каждого ответа, в том числе пустого.
            status, note = verify(text or "", deepcopy(observations))
            attempts.append(dict(step=step, status=status, note=note))
            if status in ("принят", "отказ"):
                return stop(status)
            if status != "отклонён":
                raise ValueError("Неизвестный результат проверки")
            if len(attempts) > max_fixes:
                return stop(status)
            if step < max_steps:
                history.append({"role": "user", "content": "Исправьте ответ. " + note})
            continue
        group = set()
        for c in calls:
            key = c.get("id") if isinstance(c, dict) else None
            if not isinstance(key, str) or not key.strip() or key in seen or key in group:
                return stop("неверный номер вызова")
            group.add(key)
        seen.update(group)
        entry["tool_calls"] = deepcopy(calls)
        history.append(entry)
        for call in calls:
            value = dispatch(call, schemas, impl)
            raw = json.dumps(value, ensure_ascii=False, allow_nan=False)
            observations.append(dict(step=step, call=deepcopy(call), result=value))
            history.append({"role": "tool", "tool_call_id": call["id"], "content": raw})
    return stop("исчерпан предел шагов")


def batch(*pairs, prefix="t"):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"{prefix}-{i}", "type": "function", "function": {
            "name": k, "arguments": json.dumps(args, ensure_ascii=False)}}
        for i, (k, args) in enumerate(pairs, 1)]}


def scripted(*steps):
    it = iter(steps)
    def respond(messages, tools):
        s = next(it)
        return {"role": "assistant", "content": s} if isinstance(s, str) else deepcopy(s)
    return respond

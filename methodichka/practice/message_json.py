"""Общие правила чтения сообщений и планов. Проверку полей задаёт получатель."""
import json
from math import isfinite


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Повтор поля в JSON")
    return result


def finite_number(raw):
    value = float(raw)
    if not isfinite(value):
        raise ValueError("Ожидается конечное число")
    return value


def load_message(raw):
    if not isinstance(raw, str):
        raise ValueError("Ожидается строка JSON")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=finite_number, parse_float=finite_number)

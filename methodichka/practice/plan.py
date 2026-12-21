"""Список шагов с обратными ссылками на результаты. Переменные — только значения полей.
Допустимы #E1, #E2.код, #E1.родитель[0]. Ссылка на будущий шаг не разрешена.
"""
import re
from message_json import load_message

REF = re.compile(r"(#E[1-9]\d*)(?:\.([^\W\d]\w*))?(?:\[(0|[1-9]\d*)\])?")


def resolve(value, env):
    if not isinstance(value, str) or not value.startswith("#"):
        return value
    match = REF.fullmatch(value)
    if not match:
        raise ValueError("Нужна ссылка вида #E1.поле[0]")
    var, field, index = match.groups()
    if var not in env:
        raise ValueError(f"Сначала получите значение {var}")
    result = env[var]
    if field:
        if not isinstance(result, dict) or field not in result:
            raise ValueError(f"Нет поля {field} у {var}")
        result = result[field]
    if index is not None:
        if not isinstance(result, list) or not 0 <= int(index) < len(result):
            raise ValueError("Нет элемента с таким номером")
        result = result[int(index)]
    # Строка извлекается единожды. Даже если она похожа на ссылку, это данные.
    if type(result) not in (str, int, bool):
        raise ValueError("В этом плане аргумент должен быть скаляром")
    return result


def execute(raw, call, *, cap=6):
    env, actions = {}, []
    try:
        if not isinstance(raw, str) or len(raw) > 4096:
            raise ValueError("План длиннее 4096 знаков")
        steps = load_message(raw)
        if not isinstance(steps, list) or not 1 <= len(steps) <= cap:
            raise ValueError(f"Укажите от 1 до {cap} шагов")
        for i, task in enumerate(steps, 1):
            if (not isinstance(task, dict) or set(task) != {"name", "args"}
                    or not isinstance(task["args"], dict) or not isinstance(task["name"], str)):
                raise ValueError('Шаг имеет поля "name" и "args"')
            args = {k: resolve(v, env) for k, v in task["args"].items()}
            action = call(task["name"], args)
            actions.append(action)
            value = action["result"]
            if isinstance(value, dict) and "ошибка" in value:
                raise ValueError(value["ошибка"])
            env[f"#E{i}"] = value
    except (ValueError, RecursionError) as err:
        return actions, f"Шаг {len(env)+1}. {str(err)[:160]}"
    return actions, None

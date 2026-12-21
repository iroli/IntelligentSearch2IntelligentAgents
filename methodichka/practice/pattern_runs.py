"""Глава 12. Цена и проверка разных способов подготовить один ответ.
По умолчанию воспроизводит записанные входы, результаты функций и сообщения без сети.
С --port укажите доверенную копию курса, локальную BGE-M3 и новый файл наблюдений.
"""
from argparse import ArgumentParser
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

from agent_credit import CASES, RULES, tools, functions, checker
from agent_live import connection, Turn
from agent_loop import batch, decode, dispatch
from agent_tokens import ROOT, read
from plan import execute


def string(value):
    return json.dumps(value, ensure_ascii=False)


def ask(model, instruction, question):
    messages = [{"role": "system", "content": instruction}, {"role": "user", "content": question}]
    return model(messages, []).get("content") or ""


def load_course(root, bge):
    from agent_study import limit_calls
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    sys.path.insert(0, str(root.resolve()/"lecture_9"/"agent"))
    import tools_editor as domain
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(2)
    assert domain.TOOLS == read("editor-tools")[:-1]
    domain._bge[:] = [SentenceTransformer(str(bge.resolve()), device="cpu", local_files_only=True,
                                           model_kwargs={"use_safetensors": True})]
    limit_calls(domain)
    return domain.IMPL


def validate_editor(args, spec):
    fields = spec["properties"]
    if not set(spec["required"]) <= args.keys() <= fields.keys():
        raise ValueError("Сверьте имена полей")
    kinds = {"string": str, "integer": int, "boolean": bool}
    for k, v in args.items():
        if type(v) != kinds[fields[k]["type"]]:
            raise ValueError(f"Неверный тип аргумента {k}")
        if type(v) is str and not 0 < len(v.strip()) <= 300:
            raise ValueError("Ожидается от 1 до 300 знаков")
        if type(v) is int and not 1 <= v <= 20:
            raise ValueError("Ожидается число от 1 до 20")


def observation(name, args, result):
    return dict(name=name, args=args, result=result)


class Experiment:
    def __init__(self, kind, impl=None, saved=None):
        self.kind, self.actions = kind, []
        self.saved = saved
        if kind == "editor":
            m = read("editor-1")["messages"]
            self.question = m[1]["content"]
            self.tools = read("editor-tools")[:-1]
            self.system = ("Подготовьте одну строку с решением по всем восьми статьям. "
                           "Установите непротиворечивость, получите список кандидатов и отчёт о нарушениях. "
                           "Из кандидатов исключите статьи с нарушениями уровня Violation. "
                           "В конце приведите код пункта, по которому исключена опоздавшая статья. "
                           "Формат строки «Готовы к решению: ИДЕНТИФИКАТОРЫ [КОД]». Разделяйте коды статей запятыми.")
            self.impl = impl
        else:
            self.question, self.system = CASES[kind], RULES
            self.tools = tools()
            self.impl = functions()
        self.schemas = {s["function"]["name"]: s["function"]["parameters"] for s in self.tools}

    def call(self, name, args):
        if name not in self.schemas:
            result = {"ошибка": "Неизвестная функция"}
        elif self.kind == "editor":
            try:
                validate_editor(args, self.schemas[name])
                if self.impl is None:
                    item = self.saved[len(self.actions)]
                    assert (item["name"], item["args"]) == (name, args)
                    result = item["result"]
                else:
                    result = json.loads(string(self.impl[name](**args)))
            except ValueError as exc:
                result = {"ошибка": str(exc)}
        else:
            msg = batch((name, args))["tool_calls"][0]
            result = dispatch(msg, self.schemas, self.impl)
        item = observation(name, args, result)
        self.actions.append(item)
        return item

    def judge(self, text):
        if self.kind == "editor":
            # В этом опыте проверяем только точный состав и одно основание.
            results = {item["name"]: item["result"] for item in self.actions}
            m = re.fullmatch(r"Готовы к решению: (P\d+(?:, *P\d+)*) \[(R\d+)\]\.?", text.strip())
            if not m:
                return ["отклонён", "форма"]
            ready = results.get("ready_articles", {}).get("готовы", [])
            violation = results.get("validate_data", {})
            actual = set(violation.get("статьи_с_нарушениями", []))
            expected = set(ready) - actual
            rows = [r for r in violation.get("нарушения", []) if r["строгость"] == "Violation"]
            if (not results.get("check_consistency", {}).get("непротиворечива")
                    or actual != {r["статья"] for r in rows}
                    or not any(r["статья"] == "P5" and r["запись"] == m[2] == "R66" for r in rows)):
                return ["отклонён", "не хватает сведений или неверна ссылка"]
            return ["принят", "список и R66"] if sorted(expected) == re.split(", *", m[1]) else [
                "отклонён", "состав списка"]
        docs = [dict(call=batch((v["name"], v["args"]))["tool_calls"][0], result=v["result"])
                for v in self.actions]
        return list(checker(self.kind)(text, docs))

    def solve(self, model, results):
        return ask(model, self.system, self.question+"\nПолученные данные\n"+string(results))

    def chain(self, model):
        if self.kind == "editor":
            for name in ("check_consistency", "validate_data", "ready_articles"):
                self.call(name, {})
        elif self.kind == "credit":
            self.call("read_rule", dict(code="R34"))
            self.call("journal", dict(who="все"))
        else:
            source = self.call("read_rule", dict(code="R34"))["result"]["код"]
            self.call("graph", dict(op="SELECT", source=source))
        return self.solve(model, self.actions)

    def react(self, model):
        history = [{"role": "system", "content": self.system}, {"role": "user", "content": self.question}]
        used = set()
        for _ in range(8):
            m = model(deepcopy(history), self.tools)
            calls = m.get("tool_calls") or []
            if m.get("role") != "assistant" or not isinstance(calls, list) or len(calls) > 5:
                return ""
            if not calls:
                return m.get("content") or ""
            history.append(m)
            for c in calls:
                if (not isinstance(c, dict) or not isinstance(c.get("id"), str)
                        or not c["id"].strip() or c["id"] in used):
                    return ""
                used.add(c["id"])
                f = c.get("function")
                if not isinstance(f, dict) or not isinstance(f.get("name"), str) or c.get("type") != "function":
                    return ""
                try:
                    out = self.call(f["name"], decode(f.get("arguments")))["result"]
                except ValueError as error:
                    out = {"ошибка": str(error)}
                history.append({"role": "tool", "tool_call_id": c["id"], "content": string(out)})
        return ""

    def plan(self, model):
        brief = ("Составьте только план вызовов в виде массива JSON из одного или нескольких "
                 'объектов {"name":"имя функции","args":{}}. Не используйте Markdown. '
                 'Нумерация шагов с единицы. При необходимости в аргументе допустима ссылка на '
                 'результат предыдущего шага вида "#E1.код". Список функций\n'+string(self.tools))
        goal = self.question
        if self.kind == "deps":
            goal += ('\nПрочтите R34 функцией read_rule. Подставьте полученный код '
                     'во второй шаг graph (op SELECT), в поле source укажите ссылку "#E1.код".')
        else:
            goal += "\nТребуется проверить непротиворечивость, получить кандидатов и нарушения."
        correction = ""
        for i in range(2):
            plan = ask(model, brief, goal+correction)
            out, error = execute(plan, self.call)
            if not error:
                return self.solve(model, out)
            correction = "\nИсправьте весь план.\n"+plan[:1500]+"\n"+error
        return ""

    def team(self, model, full=False):
        # У обеих ролей одна и та же модель, входы разделены. Функции выбирает программа.
        group = [self.call(k, {}) for k in ("check_consistency", "ready_articles", "validate_data")]
        rules = [self.call("graph_deps", dict(record_id="R65"))]
        notes = []
        for question, items in (("Какие статьи готовы? Укажите нарушения и сроки.", group),
                                ("От каких пунктов зависит R65?", rules)):
            view = ask(model, "Ответьте по записям, до 250 знаков. Сохраните все коды.",
                       question+"\n"+string(items))
            notes.append(dict(report=view, **({"records": items} if full else {})))
        return self.solve(model, notes)
def critic(model, draft, strict):
    m = read("editor-1")["messages"]
    evidence = [json.loads(m[i]["content"]) for i in (3, 5, 7)]
    proposals = {"extra": read("ollama_editor_готовность")["messages"][-1]["content"],
                 "list": read("protocols_numbers")["прогоны"]["editor_готовность"]["ответ"]}
    rule = ("Оцените только два свойства черновика. Укажите ошибки и закончите словом "
            "«ПРИНЯТ» или «ОТКЛОНЁН».") if strict else (
            "Проверьте черновик по результатам инструментов. Укажите ошибки и закончите "
            "словом «ПРИНЯТ» или «ОТКЛОНЁН».")
    if strict:
        rule += (" Сверьте набор статей первой строки со списком готовых за вычетом всех статей "
                 "с нарушениями уровня Violation. Все коды в квадратных скобках должны "
                 "присутствовать в отчётах инструментов.")
    reply = ask(model, rule, string(evidence)+"\nЧерновик\n"+proposals[draft])
    return reply, ["проверить вручную", "есть P5 и T09" if draft == "extra" else "оба свойства соблюдены"]


def totals(case):
    rows = case["log"]
    return [len(rows), len(case["actions"]), sum(r["usage"]["prompt_tokens"] for r in rows),
            sum(r["usage"]["completion_tokens"] for r in rows), case["seconds"]]


def study(path=ROOT/"patterns12.json", *, port=None, model="qwen3:1.7b", course=None, bge=None):
    stored, impl = None, None
    if port is None:
        stored = json.loads(path.read_text(encoding="utf-8"))
        setup = stored["setup"]
    else:
        if path.exists():
            raise FileExistsError(path)
        setup = connection(port, model)
        impl = load_course(course, bge)
    report = dict(setup=setup, cases={})
    groups = dict(editor=("bare", "chain", "react", "plan", "team", "full"),
                  credit=("chain", "react"), deps=("chain", "react", "plan"),
                  critic=("extra-basic", "extra-rules", "list-basic", "list-rules"))
    print("Опыт, обращения, функции, вход, выход, секунды, решение")
    for kind, versions in groups.items():
        for version in versions:
            key = f"{kind}-{version}"
            prior = stored["cases"][key] if stored else None
            turn = Turn(setup["params"], port=port, stored=prior["log"] if prior else None)
            exp = Experiment("editor" if kind == "critic" else kind, impl,
                             saved=prior["actions"] if prior else None)
            start = perf_counter()
            if kind == "critic":
                name, rules = version.split("-")
                answer, decision = critic(turn, name, rules == "rules")
            else:
                if version == "bare":
                    msg = turn([{"role": "user", "content": exp.question}], [])
                    answer = msg.get("content") or ""
                elif version == "full":
                    answer = exp.team(turn, full=True)
                else:
                    answer = getattr(exp, version)(turn)
                decision = exp.judge(answer)
            elapsed = round(perf_counter()-start, 3)
            case = dict(log=turn.log, actions=exp.actions, answer=answer, judge=decision,
                        seconds=prior["seconds"] if prior else elapsed)
            print(key, *totals(case), *decision, flush=True)
            if prior and case != prior:
                raise ValueError(f"Расхождение с протоколом {key}")
            report["cases"][key] = case
    if stored is None:
        with path.open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
            f.write("\n")
    elif report != stored:
        raise ValueError("Число или состав опытов расходится с записью")
    return report


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--model", default="qwen3:1.7b")
    p.add_argument("--port", type=int, help="локальный сервер Ollama")
    p.add_argument("--file", type=Path, help="для нового опыта укажите свободное имя")
    p.add_argument("--course", type=Path)
    p.add_argument("--bge", type=Path)
    a = p.parse_args()
    if a.port is not None and not (a.file and a.course and a.bge):
        p.error("новый опыт требует --course, --bge, --file")
    study(a.file or ROOT/"patterns12.json", port=a.port, model=a.model, course=a.course, bge=a.bge)

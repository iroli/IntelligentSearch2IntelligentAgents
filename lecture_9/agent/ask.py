#!/usr/bin/env python3
"""Агент практикума 2 из командной строки: вопрос, протокол, итог проверки, расход токенов.

    python3 ask.py "Какие статьи можно выносить на решение редколлегии?"   агент редактора, модель по .env
    python3 ask.py --scenario срок                       вопрос записанного сценария
    python3 ask.py --domain onegin "Как Онегин ответил на письмо Татьяны?"
    python3 ask.py --stub --scenario готовность          заглушка: план вызовов записан, инструменты настоящие
    python3 ask.py --plain --scenario готовность         модель без инструментов и без AGENTS.md (пример 1)
    python3 ask.py --replay records/editor_срок.json     повтор записанного прогона
    python3 ask.py --scenario срок --record              прогон с моделью сохраняется в records/ для работы без сети
    python3 ask.py --list                                сценарии обоих агентов
    python3 ask.py --status                              модель, ключ, Java, Ollama

Без модели вопрос сценария идёт по записи из records/, если она есть, иначе по плану заглушки.
Каждый прогон сохраняется в runs/: протокол, итог проверки, расход.
"""
import argparse
import datetime
import importlib
import json
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from agent_core import run_agent, scripted_llm  # noqa: E402
import llm_p2  # noqa: E402
from verify import Session, VERIFY_TOOL, verify  # noqa: E402

DOMAINS = {"editor": "tools_editor", "onegin": "tools_onegin"}
STUB_MARK = "[запись ответа модели]\n"


def load_domain(name):
    return importlib.import_module(DOMAINS[name])


def system_prompt(dom):
    """Инструкция агента: файл AGENTS.md. Тот же файл Goose читает из рабочей папки."""
    return dom.AGENTS_MD.read_text(encoding="utf-8")


def stub_llm(dom, scenario):
    question, plan, answer = dom.SCENARIOS[scenario]
    return scripted_llm(plan, STUB_MARK + answer)


def replay_llm(path):
    """Повтор записанного прогона: ответы модели берутся из записи, инструменты выполняются заново."""
    rec = json.load(open(path, encoding="utf-8"))
    turns = iter([m for m in rec["messages"] if m["role"] == "assistant"])

    def llm(messages, tools):
        return next(turns, None) or {"role": "assistant", "content": "[запись закончилась]"}
    return llm, rec


def record_path(domain, scenario):
    return HERE / "records" / f"{domain}_{scenario.replace(' ', '_')}.json"


def run(question, domain="editor", llm=None, label="", max_steps=12):
    """Один прогон агента: протокол run_agent, итог проверки verify, расход по METER."""
    dom = load_domain(domain)
    session = Session(dom)
    llm_p2.METER.reset()
    msgs = run_agent(question, llm, system_prompt(dom), dom.TOOLS + [VERIFY_TOOL], session.wrap(), max_steps=max_steps)
    return {"вопрос": question, "агент": domain, "модель": label,
            "время": datetime.datetime.now().isoformat(timespec="seconds"),
            "messages": msgs, "проверка": verify(msgs, dom), "расход": llm_p2.METER.summary()}


def report(rec):
    p = rec["проверка"]
    print("\nитог проверки:", p["итог"])
    for k in ("ссылки", "нет в протоколе", "решение", "атрибуция", "замечания"):
        if p.get(k):
            print(f"  {k}: {json.dumps(p[k], ensure_ascii=False)}")
    r = rec["расход"]
    if r["вызовов модели"]:
        print(f"расход: вызовов модели {r['вызовов модели']}, {r['секунд']} с, токенов запроса {r['токенов запроса']}, "
              f"ответа {r['токенов ответа']}")


def save(rec, folder, name):
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


PLAIN = {"editor": "Ты ассистент редактора сборника. Отвечай по-русски.",
         "onegin": "Ты помощник читателя романа «Евгений Онегин». Отвечай по-русски."}


def plain(question, domain, backend=None):
    """Пример 1: вопрос модели без инструментов и без AGENTS.md, ответ проверяет тот же верификатор."""
    llm, label = llm_p2.pick_llm(backend)
    if llm is None:
        sys.exit(label + ". Для --plain нужна модель")
    print("модель:", label, "\nвопрос:", question, "\n")
    llm_p2.METER.reset()
    msgs = [{"role": "system", "content": PLAIN[domain]}, {"role": "user", "content": question}]
    msgs.append(llm(msgs, []))
    print("ответ модели без инструментов:\n" + (msgs[-1].get("content") or ""))
    rec = {"вопрос": question, "агент": domain, "модель": label, "messages": msgs,
           "проверка": verify(msgs, load_domain(domain)), "расход": llm_p2.METER.summary()}
    report(rec)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    print("протокол:", save(rec, HERE / "runs", f"{stamp}_{domain}_без_инструментов.json"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="*")
    ap.add_argument("--domain", choices=DOMAINS, default="editor")
    ap.add_argument("--scenario")
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--replay")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--backend", choices=["yandex", "openai", "ollama"])
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()

    if a.status:
        print(json.dumps(llm_p2.status(), ensure_ascii=False, indent=1))
        print("Java:", "есть" if shutil.which("java") else "нет: инструменты машины вывода вернут ошибку")
        return
    if a.list:
        for d in DOMAINS:
            for name, (q, plan, _) in load_domain(d).SCENARIOS.items():
                print(f"--domain {d} --scenario {name!r}: {q}  (план заглушки: {len(plan)} вызовов)")
        return

    dom = load_domain(a.domain)
    question = " ".join(a.question)
    if a.scenario:
        if a.scenario not in dom.SCENARIOS:
            sys.exit(f"сценария {a.scenario!r} нет: {', '.join(dom.SCENARIOS)}")
        question = question or dom.SCENARIOS[a.scenario][0]
    if not question:
        sys.exit("нужен вопрос или --scenario; список сценариев: python3 ask.py --list")

    if a.plain:
        plain(question, a.domain, a.backend)
        return
    if a.stub:
        llm, label = stub_llm(dom, a.scenario or next(iter(dom.SCENARIOS))), "заглушка: план вызовов и ответ записаны"
    elif a.replay:
        llm, rec = replay_llm(a.replay)
        label = "повтор записи: " + rec.get("модель", "")
    else:
        llm, label = llm_p2.pick_llm(a.backend)
        if llm is None and a.scenario and record_path(a.domain, a.scenario).exists():
            llm, rec = replay_llm(record_path(a.domain, a.scenario))
            label = f"{label}. Показ по записи прогона: {rec.get('модель', '')}"
        elif llm is None and a.scenario:
            llm, label = stub_llm(dom, a.scenario), f"{label}. Показ по плану заглушки"
        elif llm is None:
            sys.exit(label + ". Задайте ключ в .env или возьмите вопрос из --list с --stub")
    print("модель:", label)
    print("вопрос:", question, "\n")

    rec = run(question, a.domain, llm, label, a.max_steps)
    report(rec)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    print("протокол:", save(rec, HERE / "runs", f"{stamp}_{a.domain}_{(a.scenario or 'вопрос').replace(' ', '_')}.json"))
    if a.record and a.scenario:
        print("запись для работы без сети:", save(rec, HERE / "records", record_path(a.domain, a.scenario).name))


if __name__ == "__main__":
    main()

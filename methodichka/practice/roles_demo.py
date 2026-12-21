"""Роли из занятия 12. Сравнить план, замечание, память и передачу сведений.
Выполняет проверенные учебные программы из доверенной копии курса в автономном режиме.
"""
from argparse import ArgumentParser
import contextlib
import json
import os
from pathlib import Path
import sys


PEOPLE = ("Гарри Поттер", "Гермиона Грейнджер", "Рон Уизли", "Драко Малфой",
          "Северус Снегг", "Невилл Долгопупс", "Полумна Лавгуд", "Джинни Уизли",
          "Сириус Блэк", "Римус Люпин", "Альбус Дамблдор", "Минерва Макгонагалл",
          "Рубеус Хагрид", "Люциус Малфой", "Беллатриса Лестрейндж", "Нимфадора Тонкс",
          "Перси Уизли", "Седрик Диггори", "Чжоу Чанг", "Аластор Грюм")


def measure(people, cuts, host, a):
    data = []
    for name in people:
        raw, values = a._facts_of(host, name)
        assert values, name
        line = a.compose([("hp__get_entity", raw)])
        by_rel = raw["факты"]
        facts = [(r, val, j) for r in ("учился_на_факультете", "родитель", "член_организации")
                 for j, val in enumerate(by_rel.get(r, []))]
        assert [f[1] for f in facts] == values
        # Для каждой позиции считаем вхождение названия и наличие целого значения
        # в составе нужного поля фактического отчёта, до обрезки.
        seen = []
        for rel, val, j in facts:
            title = rel.replace("_", " ") + ": "
            prefix = title + ", ".join(by_rel[rel][:j+1])
            if j < 4:
                end = line.index(prefix) + len(prefix)
            else:
                end = None
            locations = []
            for cut in cuts:
                test = f"{name}: {line[:cut]}"
                locations.append([int(val in test), int(end is not None and end <= len(line[:cut]))])
            seen.append(dict(rel=rel, rank=j+1, found=locations))
        data.append(dict(characters=len(line), facts=seen))
    return data


def task(script_path):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["P3_OFFLINE"] = "1"
    sys.path.insert(0, str(script_path.resolve()))
    import hp_agent as a
    import hp_memory as mem
    questions = ["На каких факультетах учились родители Драко Малфоя?",
                 "На каком факультете учился Северус Снегг?",
                 "Кто родители Гермионы Грейнджер?"]
    with contextlib.closing(a.Host(servers={"hp": "hp_tools"}, max_steps=50)) as host:
        plan = a.plan_execute(host, questions[0])
        print("План", plan["ответ"], plan["пересмотр"])
        assert not plan["пересмотр"] and len(plan["план"]) == 3
        assert plan["ответ"].count("Слизерин") == 2
        comments = a.critic_refine(host, questions[1],
            draft="Северус Снегг учился на факультете Гриффиндор (граф: get_entity).")
        print("Критик", [c["итог"] for c in comments])
        assert [c["итог"] for c in comments] == ["отклонён", "принят"]
        assert "Слизерин" in comments[-1]["ответ"]
        outcomes = []
        for active in (True, False):
            memory = mem.LongTermMemory()
            if not active:
                memory.recall = lambda *args, **kw: []
            before = len(host.log)
            pair = a.reflexion(host, questions[2], memory)
            actions = [t[0] for t in host.log[before:]]
            v = [pair["попытка_1"]["итог"], pair["прочитан_урок"], pair["попытка_2"]["итог"]]
            print("Память", active, v, actions)
            outcomes.append((v, actions, pair["попытка_2"]["ответ"]))
        assert outcomes[0][1:] == outcomes[1][1:]
        assert not outcomes[1][0][1]
        cuts = [60, 120, 180, 240, 360, None]
        data = measure(PEOPLE, cuts, host, a)
    with contextlib.closing(a.Host(servers={"hp": "hp_tools"})) as host:
        reference = a.broken_telephone(host, PEOPLE, summary_chars=120)
    print("Счёт программы занятия", reference)
    all_facts = [f for item in data for f in item["facts"]]
    for j, cut in enumerate(cuts):
        count = [sum(f["found"][j][m] for f in all_facts) for m in range(2)]
        print(cut, len(all_facts), "вхождение, поле", *count)
        if cut in (120, None):
            key = "дошло_при_раздельном_контексте" if cut else "дошло_при_общем_протоколе"
            assert round(count[0] / len(all_facts), 3) == reference[key]
    return dict(cuts=cuts, rows=data, memory=[v for v, _, _ in outcomes], actions=outcomes[0][1])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--course", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = task(args.course/"lecture_12/scripts")
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
            f.write("\n")

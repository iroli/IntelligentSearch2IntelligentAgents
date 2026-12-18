"""Выгрузка графа знаний практикума 3 в хранилище Obsidian.

Каждая сущность, глава и роман становится заметкой; факты графа записываются строками «свойство:: [[заметка]]»,
поэтому вид графа Obsidian рисует связи, а дополнение Dataview читает их как поля. Выведенное машиной вывода
Pellet (дедушки и бабушки, предки, определяемые классы) идёт отдельным разделом и тегами.

  python3 scripts/export_obsidian.py                 # хранилище в obsidian_vault/
  python3 scripts/export_obsidian.py --out ПУТЬ      # в другую папку (папка очищается от прежних заметок)

Тексты описаний — из «Гарри Поттер вики», лицензия CC BY-SA 3.0; в каждой заметке указан источник.
"""
import argparse
import collections
import json
import pathlib
import re
import shutil

from rdflib import RDF, RDFS, Graph, URIRef

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
HP = "http://kurs.vmk.msu/hp#"

FOLDER = {"Персонаж": "Персонажи", "Животное": "Персонажи",
          "Место": "Места", "Помещение": "Места", "Здание": "Места",
          "Организация": "Организации", "Команда": "Организации", "Школа": "Организации", "Факультет": "Организации",
          "Семья": "Семьи",
          "Заклинание": "Магия", "Зелье": "Магия", "Растение": "Магия", "ВидСущества": "Магия",
          "Предмет": "Предметы", "ВолшебнаяПалочка": "Предметы", "Метла": "Предметы", "Крестраж": "Предметы", "Книга": "Предметы",
          "Понятие": "Понятия", "Событие": "Понятия", "УчебнаяДисциплина": "Понятия", "Роман": "Романы"}
SKIP_PROPS = {"действует_в", "упоминается_в", "появляется_в", "действует_в_романе", "глава_романа", "источник", "правка"}
HUB_PROPS = {"вид", "статус_крови"}               # связи «со всеми»: пишутся текстом, иначе один узел стягивает граф
INFERRED_PROPS = {"дед_или_бабушка", "предок", "находится_в"}
DEFINED = {"Гриффиндорец", "Слизеринец", "Когтевранец", "Пуффендуец", "ПожирательСмерти", "ЧленОрденаФеникса", "Родитель"}

# цвета групп в виде графа: (запрос, RGB)
COLORS = [("tag:#Факультет", (205, 40, 45)), ("tag:#Персонаж", (35, 70, 200)), ("tag:#Животное", (90, 140, 230)),
          ("tag:#Организация OR tag:#Команда OR tag:#Школа", (232, 160, 0)), ("tag:#Семья", (180, 110, 40)),
          ("tag:#Место OR tag:#Помещение OR tag:#Здание", (30, 130, 50)),
          ("tag:#Заклинание OR tag:#Зелье OR tag:#Растение OR tag:#ВидСущества", (150, 60, 170)),
          ("tag:#Предмет OR tag:#ВолшебнаяПалочка OR tag:#Метла OR tag:#Крестраж OR tag:#Книга", (120, 120, 120)),
          ("tag:#Роман", (0, 0, 0)), ("tag:#Глава", (200, 200, 200))]


def safe(name):
    """Имя файла, допустимое в Obsidian: без \\ / : * ? \" < > | # ^ [ ]."""
    name = re.sub(r'[\\/:*?"<>|#^\[\]]', " ", name)
    return re.sub(r"\s+", " ", name).strip(" .")


def yaml_list(xs):
    return "[" + ", ".join(json.dumps(x, ensure_ascii=False) for x in xs) + "]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "obsidian_vault"))
    ap.add_argument("--chapters-in-graph", action="store_true", help="не скрывать главы и романы в виде графа")
    args = ap.parse_args()
    out = pathlib.Path(args.out)

    entities = json.load(open(DATA / "entities.json", encoding="utf-8"))
    chapters = json.load(open(DATA / "chapters.json", encoding="utf-8"))
    books = json.load(open(DATA / "books.json", encoding="utf-8"))
    first_passage = {}
    for line in open(DATA / "passages.jsonl", encoding="utf-8"):
        p = json.loads(line)
        first_passage.setdefault(p["source"], p)
    g = Graph().parse(DATA / "hp_graph.ttl")
    inf = Graph().parse(DATA / "hp_inferred.ttl")

    # имена заметок
    book_by_id = {b["id"]: b for b in books}
    note, folder = {}, {}
    for e in entities:
        if e["type"] == "Роман":
            continue
        note[e["id"]], folder[e["id"]] = safe(e["title"]), FOLDER.get(e["type"], "Понятия")
    for b in books:
        note[b["id"]], folder[b["id"]] = safe(b["title"]), "Романы"
    for c in chapters:
        b = book_by_id[c["book"]]
        note[c["id"]], folder[c["id"]] = safe(f"{b['abbr']} {int(c['number']):02d}. {c['title']}"), "Главы"
    seen = collections.Counter(note.values())
    for k, v in list(note.items()):                     # редкие совпадения имён разводятся идентификатором
        if seen[v] > 1:
            note[k] = safe(f"{v} ({k})")
    roman_entity = {e["id"]: e for e in entities if e["type"] == "Роман"}
    for b in books:                                     # статья вики о романе и сам роман — одна заметка
        for eid, e in roman_entity.items():
            if e["title"] == b["title"]:
                note[eid] = note[b["id"]]

    def link(uri):
        k = str(uri).replace(HP, "")
        return f"[[{note[k]}]]" if k in note else None

    def facts(graph, s, props=None):
        out = collections.OrderedDict()
        for p, o in sorted(graph.predicate_objects(s), key=lambda t: str(t[0])):
            name = str(p).replace(HP, "")
            if not str(p).startswith(HP) or name in SKIP_PROPS or (props and name not in props):
                continue
            target = link(o) if isinstance(o, URIRef) else str(o)
            if target and name in HUB_PROPS:
                target = target.strip("[]")
            if target:
                out.setdefault(name, []).append(target)
        return out

    if out.exists():
        for sub in set(FOLDER.values()) | {"Главы", "Романы"}:
            shutil.rmtree(out / sub, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    n = collections.Counter()

    # сущности
    for e in entities:
        if e["type"] == "Роман":
            continue
        s = URIRef(HP + e["id"])
        classes = sorted(str(c).replace(HP, "") for c in inf.objects(s, RDF.type) if str(c).replace(HP, "") in DEFINED)
        tags = [e["type"]] + classes
        own = facts(g, s)
        derived = facts(inf, s, INFERRED_PROPS)
        derived = {k: [v for v in vs if v not in own.get(k, [])] for k, vs in derived.items()}
        derived = {k: vs for k, vs in derived.items() if vs}
        p = first_passage.get(e["id"])
        lines = ["---", f"тип: {e['type']}", f"tags: {yaml_list(tags)}"]
        if e["aliases"]:
            lines.append(f"aliases: {yaml_list(e['aliases'][:12])}")
        lines += [f"источник: {e['url']}", f"правка: {e['revid']}", "---", "", f"# {e['title']}", ""]
        if p:
            text = re.sub(r"\s+", " ", p["text"]).strip()
            lines += [text[:700] + ("…" if len(text) > 700 else ""), ""]
        if own:
            lines += ["## Факты графа", ""] + [f"- {k}:: {', '.join(v)}" for k, v in own.items()] + [""]
        if derived or classes:
            lines += ["## Выведено машиной вывода", ""]
            lines += [f"- {k}:: {', '.join(v)}" for k, v in derived.items()]
            if classes:
                lines.append(f"- классы:: {', '.join(classes)}")
            lines.append("")
        if e["appears_in"] or e["mentioned_in"]:
            lines += ["## Главы", ""]
            if e["appears_in"]:
                lines.append(f"- действует_в:: {', '.join(f'[[{note[c]}]]' for c in e['appears_in'] if c in note)}")
            if e["mentioned_in"]:
                lines.append(f"- упоминается_в:: {', '.join(f'[[{note[c]}]]' for c in e['mentioned_in'] if c in note)}")
            lines.append("")
        lines += ["---", f"Текст: [«Гарри Поттер вики»]({e['url']}), лицензия CC BY-SA 3.0."]
        d = out / folder[e["id"]]
        d.mkdir(exist_ok=True)
        (d / f"{note[e['id']]}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        n[folder[e["id"]]] += 1

    # главы
    for c in chapters:
        b = book_by_id[c["book"]]
        lines = ["---", "тип: Глава", 'tags: ["Глава"]', f"роман: \"[[{note[b['id']]}]]\"", f"номер: {c['number']}",
                 f"источник: {c['url']}", f"правка: {c['revid']}", "---", "", f"# {b['abbr']}, глава {c['number']}. {c['title']}", ""]
        p = first_passage.get(c["id"])
        if p:
            text = re.sub(r"\s+", " ", p["text"]).strip()
            lines += [text[:500] + ("…" if len(text) > 500 else ""), ""]
        lines += [f"- глава_романа:: [[{note[b['id']]}]]",
                  f"- действуют:: {', '.join(f'[[{note[x]}]]' for x in c['cast'] if x in note)}",
                  f"- упоминаются:: {', '.join(f'[[{note[x]}]]' for x in c['mentioned'] if x in note)}", "",
                  "---", f"Текст: [«Гарри Поттер вики»]({c['url']}), лицензия CC BY-SA 3.0."]
        (out / "Главы").mkdir(exist_ok=True)
        (out / "Главы" / f"{note[c['id']]}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        n["Главы"] += 1

    # романы
    for b in books:
        own = [c for c in chapters if c["book"] == b["id"]]
        lines = ["---", "тип: Роман", 'tags: ["Роман"]', f"год: {b['year']}", f"сокращение: {b['abbr']}", "---", "",
                 f"# {b['title']}", "", f"Роман {b['number']} из семи, {b['year']} год, {len(own)} глав.", "", "## Главы", ""]
        lines += [f"{int(c['number'])}. [[{note[c['id']]}]]" for c in sorted(own, key=lambda c: int(c["number"]))]
        (out / "Романы").mkdir(exist_ok=True)
        (out / "Романы" / f"{note[b['id']]}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        n["Романы"] += 1

    # начальная заметка
    legend = "\n".join(f"| `{q}` | rgb{c} |" for q, c in COLORS)
    (out / "Граф знаний мира Гарри Поттера.md").write_text(f"""# Граф знаний мира Гарри Поттера

Хранилище собрано из графа знаний практикума 3 скриптом `scripts/export_obsidian.py`: {sum(n.values())} заметок.
Каждая заметка — сущность графа; строки вида `родитель:: [[Лили Поттер]]` — факты графа, раздел «Выведено машиной вывода» —
тройки и классы, которые вывел Pellet.

## Как смотреть

- **Вид графа** (Ctrl+G): цвета групп ниже. По умолчанию главы и романы скрыты фильтром `-path:Главы -path:Романы`,
  иначе граф совместного действия в главах закрывает остальные связи. Чтобы увидеть главы, уберите фильтр в настройках вида.
- **Локальный граф** открытой заметки (меню заметки → «Открыть локальный граф»), глубина 2: например, Гарри Поттер,
  его родители и их родители.
- **Обратные ссылки**: у заметки факультета видны все, кто на нём учился.
- Поиск `tag:#ПожирательСмерти tag:#ЧленОрденаФеникса` находит персонажей сразу двух классов.

| Группа | Цвет |
|---|---|
{legend}

## Запросы Dataview

С дополнением Dataview строки фактов становятся полями:

```dataview
TABLE учился_на_факультете AS "Факультет", член_организации AS "Организации"
FROM "Персонажи"
WHERE contains(член_организации, [[Орден Феникса]]) AND contains(учился_на_факультете, [[Гриффиндор]])
SORT file.name
```

```dataview
TABLE родитель AS "Родители", дед_или_бабушка AS "Дедушки и бабушки (выведено)"
FROM "Персонажи"
WHERE дед_или_бабушка
```

```dataview
LIST FROM #Слизеринец AND #ЧленОрденаФеникса
```

Тексты описаний — «Гарри Поттер вики», harrypotter.fandom.com/ru, лицензия CC BY-SA 3.0.
""", encoding="utf-8")

    # настройки вида графа
    cfg = out / ".obsidian"
    cfg.mkdir(exist_ok=True)
    graph_cfg = {"collapse-filter": False, "search": "" if args.chapters_in_graph else "-path:Главы -path:Романы",
                 "showTags": False, "showAttachments": False, "hideUnresolved": True, "showOrphans": False,
                 "collapse-color-groups": False,
                 "colorGroups": [{"query": q, "color": {"a": 1, "rgb": (r << 16) + (gg << 8) + b}} for q, (r, gg, b) in COLORS],
                 "collapse-display": False, "showArrow": True, "textFadeMultiplier": -1, "nodeSizeMultiplier": 1.1,
                 "lineSizeMultiplier": 0.6, "collapse-forces": False, "centerStrength": 0.45, "repelStrength": 12,
                 "linkStrength": 1, "linkDistance": 220, "scale": 0.35}
    (cfg / "graph.json").write_text(json.dumps(graph_cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    app = cfg / "app.json"
    if not app.exists():
        app.write_text(json.dumps({"useMarkdownLinks": False, "newLinkFormat": "shortest"}, indent=1), encoding="utf-8")
    print(f"хранилище: {out}")
    print("заметок:", dict(n), "всего", sum(n.values()))


if __name__ == "__main__":
    main()

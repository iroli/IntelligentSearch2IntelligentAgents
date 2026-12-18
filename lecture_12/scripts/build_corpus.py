"""Корпус практикума 3 из выгрузки вики: книги, главы, сущности, фрагменты текста.

Вход: data/wiki_raw — выгрузка scripts/fetch_wiki.py (chapters.json, articles.json, templates.json, SOURCE.json).
Выход: data/books.json, data/chapters.json, data/entities.json, data/passages.jsonl.
Цитаты из книг ({{Цитата}}) в корпус не попадают: перевод книг охраняется авторским правом.
Запуск: python3 scripts/build_corpus.py [--wiki ПАПКА]
"""
import argparse
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import wikitext as W  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

BOOKS = [("ФК", "Гарри Поттер и Философский камень", 1997), ("ТК", "Гарри Поттер и Тайная комната", 1998),
         ("УА", "Гарри Поттер и узник Азкабана", 1999), ("КО", "Гарри Поттер и Кубок Огня", 2000),
         ("ОФ", "Гарри Поттер и Орден Феникса", 2003), ("ПП", "Гарри Поттер и Принц-полукровка", 2005),
         ("ДС", "Гарри Поттер и Дары Смерти", 2007)]

# шаблон карточки -> (класс, подкласс)
TYPE_BY_TEMPLATE = {
    "Персонаж": "Персонаж", "Карточка животного": "Животное",
    "Карточка существа": "ВидСущества", "Заклинание": "Заклинание", "Карточка зелья": "Зелье",
    "Карточка объекта": "Предмет", "Карточка волшебной палочки": "ВолшебнаяПалочка", "Карточка метлы": "Метла",
    "Карточка крестража": "Крестраж", "Карточка еды": "Предмет", "Карточка растения": "Растение",
    "Карточка локации": "Место", "Карточка помещения": "Помещение", "Карточка здания": "Здание",
    "Карточка улицы": "Место", "Карточка школы": "Школа", "Государство": "Место",
    "Карточка организации": "Организация", "Карточка команды": "Команда", "Карточка семьи": "Семья",
    "Карточка факультета": "Факультет", "Карточка дисциплины": "УчебнаяДисциплина",
    "Событие": "Событие", "Битва": "Событие", "Карточка события": "Событие",
    "Книга": "Книга", "Карточка книги": "Книга",
}
TYPE_BY_CATEGORY = [("Заклинания по алфавиту", "Заклинание"), ("Волшебные существа по алфавиту", "ВидСущества"),
                    ("Волшебные предметы", "Предмет"), ("Локации по алфавиту", "Место"),
                    ("Персонажи по алфавиту", "Персонаж"), ("Семьи/Все", "Семья"), ("Книги по алфавиту", "Книга")]
SKIP_TEMPLATES = {"месяц", "Год", "неоднозначность"}
SKIP_CATEGORIES = {"Даты", "Годы", "Неоднозначности", "Актёры и актрисы/все", "Актёры"}
SKIP_SECTIONS = re.compile(r"^(Действующие лица|Упоминаемые персонажи|Примечани|Источник|Ссылки|См\. также|Галерея|"
                           r"Появлени|За кулисами|Интересные факты|Переводы|Этимология|В фильм|В игр|Видео|Изображения|"
                           r"Список|Отличия|Внешние ссылки|Литература|Отсылки|Информация с Pottermore|Pottermore|Фильм)", re.I)

MIN_WORDS, MAX_WORDS = 60, 220


def slug(title):
    s = re.sub(r"[«»\"'(),.:;!?/\\\[\]{}#%&+*<>=`~^|@$]", " ", title)
    s = re.sub(r"\s+", "_", s.strip())
    return s.replace("—", "-").replace("–", "-")


def chunks(text):
    """Абзацы склеиваются в фрагменты от MIN_WORDS до MAX_WORDS слов; длинный абзац режется по предложениям."""
    units = []
    for par in [p.strip() for p in text.split("\n\n") if p.strip()]:
        if len(par.split()) <= MAX_WORDS:
            units.append(par)
            continue
        cur = []
        for sent in re.split(r"(?<=[.!?…])\s+", par):
            if cur and len(" ".join(cur + [sent]).split()) > MAX_WORDS:
                units.append(" ".join(cur))
                cur = []
            cur.append(sent)
        if cur:
            units.append(" ".join(cur))
    out, cur = [], ""
    for u in units:
        if cur and len((cur + " " + u).split()) > MAX_WORDS:
            out.append(cur)
            cur = u
        else:
            cur = (cur + "\n\n" + u).strip() if cur else u
    if cur:
        if out and len(cur.split()) < MIN_WORDS and len((out[-1] + " " + cur).split()) <= MAX_WORDS * 1.3:
            out[-1] = out[-1] + "\n\n" + cur
        else:
            out.append(cur)
    return [c for c in out if len(c.split()) >= 12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki", default=str(ROOT / "data" / "wiki_raw"))
    args = ap.parse_args()
    if not (pathlib.Path(args.wiki) / "chapters.json").exists():
        raise SystemExit(f"нет выгрузки вики в {args.wiki}: сначала запустите python3 scripts/fetch_wiki.py (нужна сеть)")
    wiki = pathlib.Path(args.wiki)
    chapters_raw = json.loads((wiki / "chapters.json").read_text(encoding="utf-8"))
    arts = json.loads((wiki / "articles.json").read_text(encoding="utf-8"))
    tpls = json.loads((wiki / "templates.json").read_text(encoding="utf-8"))
    source = json.loads((wiki / "SOURCE.json").read_text(encoding="utf-8"))
    pages, redirects = arts["pages"], arts["redirects"]

    def canon(t):
        t = t[0].upper() + t[1:] if t else t
        seen = set()
        while t in redirects and t not in seen:
            seen.add(t)
            t = redirects[t]
        return t

    # книги и порядок глав
    books, chapter_order = [], {}
    for n, (abbr, title, year) in enumerate(BOOKS, 1):
        books.append({"id": f"Книга_{n}", "number": n, "abbr": abbr, "title": title, "year": year})
        nav = tpls[f"Шаблон:Главы {abbr}"]["text"]
        lst = nav[nav.index("список1"):]
        lst = lst[:lst.index("группа2")] if "группа2" in lst else lst
        for k, t in enumerate(W.link_targets(lst), 1):
            chapter_order[canon(t).replace("ё", "е")] = (n, k)

    # сущности
    entities = {}
    for title, p in pages.items():
        text = p.get("text", "")
        if not text or title in chapters_raw:
            continue
        tname, fields = W.infobox(text)
        cats = set(p["categories"])
        if re.search(r"\((фильм|игра)", title) or "Перевод эксклюзивной информации с Pottermore" in cats and tname is None:
            continue
        if (tname in SKIP_TEMPLATES) or (cats & SKIP_CATEGORIES) or text.lstrip().upper().startswith("#ПЕРЕНАПРАВЛЕНИЕ"):
            continue
        etype = TYPE_BY_TEMPLATE.get(tname)
        if not etype:
            etype = next((t for c, t in TYPE_BY_CATEGORY if c in cats), "Понятие")
            fields = {} if tname not in TYPE_BY_TEMPLATE else fields
        if title in {b[1] for b in BOOKS}:
            etype = "Роман"
        entities[title] = {"id": slug(title), "title": title, "type": etype, "template": tname or "",
                           "fields": {k: v for k, v in fields.items() if v and not k.lower().startswith(("изображение", "image", "bgcolor", "цвет1", "цвет2", "герб", "gallery", "стиль"))},
                           "categories": sorted(cats), "aliases": [], "url": p["url"], "revid": p["revid"],
                           "link_count": arts["link_counts"].get(title, 0)}
    for src, dst in redirects.items():
        dst = canon(dst)
        if dst in entities and src != dst:
            entities[dst]["aliases"].append(src)
    # подписи ссылок как синонимы: [[Том Реддл|Волан-де-Морт]] даёт «Волан-де-Морт»
    from search_bm25 import Pipeline
    pipe = Pipeline(stop=True, stem=True)
    anchors = {}
    for page in list(pages.values()) + list(chapters_raw.values()):
        for m in W.LINK.finditer(page.get("text", "")):
            tgt, txt = (m.group(1) or "").strip(), W.plain(m.group(2) or "").strip()
            if not tgt or not txt or W.NS_SKIP.match(tgt):
                continue
            tgt = canon(tgt)
            if tgt in entities and 3 <= len(txt) <= 40:
                anchors[(tgt, txt)] = anchors.get((tgt, txt), 0) + 1
    for (tgt, txt), n in anchors.items():
        e = entities[tgt]
        caps = {st for tok in re.findall(r"[\w-]+", txt) if tok[:1].isupper() for st in pipe(tok)}
        new = caps - set(pipe(e["title"]))              # новое слово — имя собственное, не «сына» и не «директора»
        if n >= 2 and new and txt not in e["aliases"] and txt != e["title"]:
            e["aliases"].append(txt)
    for e in entities.values():
        name = e["fields"].get("имя") or e["fields"].get("Название") or e["fields"].get("name") or e["fields"].get("название")
        if name:
            name = W.plain(name).split("\n")[0].strip()
            if name and name != e["title"] and name not in e["aliases"]:
                e["aliases"].append(name)

    # главы
    chapters, passages = [], []
    for title, p in chapters_raw.items():
        text = p["text"]
        key = canon(title).replace("ё", "е")
        if key not in chapter_order:
            print("глава вне навигации:", title)
            continue
        bn, k = chapter_order[key]
        cid = f"Глава_{bn}_{k:02d}"
        secs = dict(W.sections(text))
        cast = [canon(t) for t in W.link_targets(secs.get("Действующие лица", ""))]
        ment = [canon(t) for t in W.link_targets(secs.get("Упоминаемые персонажи", ""))]
        chapters.append({"id": cid, "book": f"Книга_{bn}", "number": k, "title": title, "url": p["url"], "revid": p["revid"],
                         "cast": [entities[t]["id"] for t in dict.fromkeys(cast) if t in entities],
                         "mentioned": [entities[t]["id"] for t in dict.fromkeys(ment) if t in entities and t not in cast]})
        for sec, body in W.sections(text):
            sec = W.plain(sec)
            if SKIP_SECTIONS.match(sec) or re.search(r"ottermore|Роулинг|интервью", sec):
                continue
            links = [entities[canon(t)]["id"] for t in W.link_targets(body) if canon(t) in entities]
            for n, c in enumerate(chunks(W.plain(body))):
                passages.append({"id": f"{cid}#{len(passages)}", "source": cid, "kind": "глава", "book": f"Книга_{bn}",
                                 "title": f"{books[bn - 1]['abbr']}, гл. {k}. {title}", "section": sec or "Вступление",
                                 "text": c, "links": sorted(set(links)), "url": p["url"], "revid": p["revid"]})
    chapters.sort(key=lambda c: (c["book"], c["number"]))

    # фрагменты статей
    for title, e in entities.items():
        text = pages[title]["text"]
        for sec, body in W.sections(text):
            sec = W.plain(sec)
            if SKIP_SECTIONS.match(sec) or re.search(r"ottermore|Роулинг|интервью", sec):
                continue
            body_links = [entities[canon(t)]["id"] for t in W.link_targets(body) if canon(t) in entities]
            for c in chunks(W.plain(body)):
                passages.append({"id": f"{e['id']}#{len(passages)}", "source": e["id"], "kind": e["type"], "book": "",
                                 "title": title, "section": sec or "Вступление", "text": c,
                                 "links": sorted(set(body_links)), "url": e["url"], "revid": e["revid"]})

    # появления сущностей в главах
    for e in entities.values():
        e["appears_in"] = [c["id"] for c in chapters if e["id"] in c["cast"]]
        e["mentioned_in"] = [c["id"] for c in chapters if e["id"] in c["mentioned"]]

    DATA.mkdir(exist_ok=True)
    meta = dict(source, built_from="fetch_wiki.py", note="цитаты из книг исключены")
    (DATA / "SOURCE.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (DATA / "books.json").write_text(json.dumps(books, ensure_ascii=False, indent=1), encoding="utf-8")
    (DATA / "chapters.json").write_text(json.dumps(chapters, ensure_ascii=False, indent=1), encoding="utf-8")
    (DATA / "entities.json").write_text(json.dumps(sorted(entities.values(), key=lambda e: e["id"]), ensure_ascii=False, indent=1), encoding="utf-8")
    with open(DATA / "passages.jsonl", "w", encoding="utf-8") as f:
        for ps in passages:
            f.write(json.dumps(ps, ensure_ascii=False) + "\n")
    from collections import Counter
    print("книг", len(books), "глав", len(chapters), "сущностей", len(entities), "фрагментов", len(passages))
    print("типы:", Counter(e["type"] for e in entities.values()).most_common())
    print("слов во фрагментах:", sum(len(p["text"].split()) for p in passages))


if __name__ == "__main__":
    main()

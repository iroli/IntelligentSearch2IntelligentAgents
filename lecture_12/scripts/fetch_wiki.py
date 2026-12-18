"""Сбор корпуса из русской «Гарри Поттер вики» (harrypotter.fandom.com/ru, лицензия CC BY-SA).

Канон отбирается через главы книг: берутся все страницы категории «Главы книг», затем статьи, на которые
ссылаются пересказы глав. Для каждой страницы сохраняются текст вики-разметки, категории, номер правки и адрес,
чтобы у каждого утверждения корпуса было указание источника.

Запуск: python3 scripts/fetch_wiki.py [--out data/wiki_raw]
Повторный запуск докачивает только недостающие страницы.
"""
import argparse
import json
import pathlib
import re
import time
import urllib.parse
import urllib.request

API = "https://harrypotter.fandom.com/ru/api.php"
SITE = "https://harrypotter.fandom.com/ru/wiki/"
UA = "course-kg-builder/1.0 (educational knowledge-graph exercise)"
PAUSE = 1.0


def call(**params):
    params.update(format="json", formatversion="2")
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                data = json.load(r)
            time.sleep(PAUSE)
            return data
        except Exception as error:                      # сеть: подождать и повторить
            time.sleep(5 * (attempt + 1))
            last = error
    raise last


def category_members(title):
    out, cont = [], {}
    while True:
        d = call(action="query", list="categorymembers", cmtitle=title, cmlimit="500", cmnamespace="0", **cont)
        out += [m["title"] for m in d["query"]["categorymembers"]]
        if "continue" not in d:
            return out
        cont = {"cmcontinue": d["continue"]["cmcontinue"]}


def fetch_pages(titles):
    """Текст, категории и номер правки для списка заголовков, пакетами по 50; перенаправления разрешаются."""
    pages, redirects = {}, {}
    for i in range(0, len(titles), 50):
        batch = titles[i:i + 50]
        cont = {}
        while True:
            d = call(action="query", titles="|".join(batch), prop="revisions|categories", rvprop="content|ids|timestamp",
                     rvslots="main", cllimit="max", clshow="!hidden", redirects="1", **cont)
            q = d["query"]
            for r in q.get("redirects", []):
                redirects[r["from"]] = r["to"]
            for n in q.get("normalized", []):
                redirects.setdefault(n["from"], n["to"])
            for p in q["pages"]:
                if p.get("missing") or "revisions" not in p and p["title"] not in pages:
                    continue
                rec = pages.setdefault(p["title"], {"title": p["title"], "pageid": p.get("pageid"), "categories": []})
                if "revisions" in p:
                    rev = p["revisions"][0]
                    rec.update(revid=rev["revid"], timestamp=rev["timestamp"], text=rev["slots"]["main"]["content"],
                               url=SITE + urllib.parse.quote(p["title"].replace(" ", "_")))
                rec["categories"] += [c["title"].split(":", 1)[1] for c in p.get("categories", [])]
            if "continue" not in d:
                break
            cont = dict(d["continue"])
        print(f"  {min(i + 50, len(titles))} из {len(titles)}", flush=True)
    return pages, redirects


LINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
SKIP = re.compile(r"^(Файл|File|Категория|Category|Изображение|Image|Шаблон|Template|w|wikipedia|en|de|fr|pl|uk):", re.I)


def links(text):
    return [m.group(1).strip() for m in LINK.finditer(text) if not SKIP.match(m.group(1).strip())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parent.parent / "data" / "wiki_raw"))
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("главы книг")
    chapters = category_members("Категория:Главы книг")
    ch_pages, _ = fetch_pages(chapters)
    (out / "chapters.json").write_text(json.dumps(ch_pages, ensure_ascii=False, indent=1), encoding="utf-8")
    print("глав:", len(ch_pages))

    counts = {}
    for p in ch_pages.values():
        for t in set(links(p.get("text", ""))):
            t = t[0].upper() + t[1:]
            counts[t] = counts.get(t, 0) + 1
    print("ссылок из глав на разные страницы:", len(counts))

    store = out / "articles.json"
    have = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {"pages": {}, "redirects": {}}
    todo = sorted(t for t in counts if t not in have["pages"] and t not in have["redirects"] and t not in ch_pages)
    print("статей докачать:", len(todo))
    pages, redirects = fetch_pages(todo)
    have["pages"].update(pages)
    have["redirects"].update(redirects)
    have["link_counts"] = counts
    store.write_text(json.dumps(have, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {"source": "Гарри Поттер вики, https://harrypotter.fandom.com/ru", "license": "CC BY-SA 3.0",
            "fetched": time.strftime("%Y-%m-%d"), "chapters": len(ch_pages), "articles": len(have["pages"])}
    (out / "SOURCE.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()

"""Сервер MCP для OpenAlex — открытого каталога научных работ (https://openalex.org).

Без ключа доступен небольшой общий суточный лимит. Бесплатный ключ: https://openalex.org/settings/api,
затем переменная окружения OPENALEX_API_KEY.
"""
import datetime
import json
import os
import urllib.error
import urllib.parse
import urllib.request

from mcp_min import serve, tool

FIELDS = "id,doi,display_name,publication_year,cited_by_count,authorships,primary_location"


def get(path, **params):
    """Запрос к OpenAlex. Ключ идёт в адрес запроса и в ответ инструмента не попадает."""
    if os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    url = "https://api.openalex.org/" + path + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "mcp-lesson/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def line(work):
    """Одна работа — одна строка: только то, что нужно для ссылки."""
    authors = [a["author"]["display_name"] for a in work.get("authorships", [])]
    who = authors[0] + (" и др." if len(authors) > 1 else "") if authors else "без авторов"
    place = ((work.get("primary_location") or {}).get("source") or {}).get("display_name", "—")
    return " | ".join([work["id"].rsplit("/", 1)[-1], str(work.get("publication_year")), who,
                       work.get("display_name") or "без названия", place,
                       (work.get("doi") or "без DOI").replace("https://doi.org/", "doi:"),
                       f"цитирований {work.get('cited_by_count', 0)}"])


def stamp():
    return f"источник: OpenAlex, {datetime.date.today().isoformat()}"


def listing(answer):
    works = answer["results"]
    if not works:
        return "ничего не найдено\n" + stamp()
    return "\n".join(line(w) for w in works) + f"\nпоказано {len(works)} из {answer['meta']['count']}\n" + stamp()


@tool("Найти научные работы по теме. query — на английском языке, 3–6 слов. from_year — не раньше какого года. "
      "Возвращает до пяти работ: идентификатор, год, автор, название, издание, DOI, число цитирований.",
      query="string", from_year="integer")
def search_works(query, from_year):
    answer = get("works", search=query, filter=f"from_publication_date:{from_year}-01-01",
                 select=FIELDS, **{"per-page": 5})
    return listing(answer)


@tool("Проверить ссылку: существует ли работа с таким DOI и совпадает ли название. "
      "Вызывать для каждой ссылки перед тем, как включить её в список литературы.",
      doi="string", title="string")
def check_reference(doi, title):
    try:
        work = get("works/doi:" + urllib.parse.quote(doi.lower().replace("https://doi.org/", "")), select=FIELDS)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return f"в OpenAlex нет работы с DOI {doi}\n" + stamp()
        raise
    same = set(title.lower().split()) & set((work["display_name"] or "").lower().split())
    share = len(same) / max(1, len(set(title.lower().split())))
    verdict = "название совпадает" if share > 0.8 else "НАЗВАНИЕ ДРУГОЕ"
    return f"{verdict}\n{line(work)}\n" + stamp()


@tool("Найти работы, которые цитируют данную. work_id — идентификатор OpenAlex вида W4416186944.",
      work_id="string")
def cited_by(work_id):
    answer = get("works", filter=f"cites:{work_id}", sort="cited_by_count:desc", select=FIELDS,
                 **{"per-page": 5})
    return listing(answer)


if __name__ == "__main__":
    serve()

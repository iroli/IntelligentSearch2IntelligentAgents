"""Сверка библиографического примера главы 14 по журналу и записям занятия 11."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
from unicodedata import normalize

from ch01 import DATA

FILE = DATA / "mcp" / "references.json"


def title(text):
    return tuple(re.findall(r"[^\W_]+", normalize("NFKC", text).casefold()))


def old_match(given, found):
    words = set(given.lower().split())
    return len(words & set(found.lower().split())) / max(len(words), 1) > .8


def compact(work):
    # Поля, по которым занятие формирует библиографическую строку.
    by = work["authorships"]
    name = by[0]["author"]["display_name"] + (" и др." if len(by) > 1 else "") if by else "без авторов"
    return [work["id"].rsplit("/", 1)[-1], str(work["publication_year"]), name, work["display_name"],
            ((work.get("primary_location") or {}).get("source") or {}).get("display_name", "—"),
            (work["doi"] or "без DOI").replace("https://doi.org/", "doi:"),
            "цитирований " + str(work["cited_by_count"])]


def read_demo(course):
    base = Path(course) / "lecture_11" / "openalex" / "data"

    def read(name):
        return (base / name).read_text(encoding="utf-8")

    raw = json.loads(read("openalex_raw_sample.json"))
    one = json.loads(raw["text"])
    assert len(one["results"]) == 1
    work = one["results"][0]
    sample = dict(date=raw["date"], chars=len(raw["text"]), fields=len(work), row=compact(work),
                  count=one["meta"]["count"])
    works = {}
    for key, item in json.loads(read("openalex_cache.json")).items():
        if key.startswith("works/doi:"):
            doi = key.split("?", 1)[0][10:]
            works[doi] = compact(item["json"]) if "json" in item else item["http_error"]
    requests, responses = {}, {}
    for line in read("refs_exchange.log").splitlines():
        if not line.strip():
            continue
        msg = json.loads(line[3:])
        if line.startswith("->") and msg["method"] == "tools/call":
            assert msg["params"]["name"] == "check_reference"
            requests[msg["id"]] = msg["params"]["arguments"]
        if line.startswith("<-") and msg["id"] in requests:
            assert msg["id"] not in responses
            responses[msg["id"]] = msg["result"]["content"][0]["text"]
    assert len(requests) == 4 and requests.keys() == responses.keys()
    questions = []
    for i, args in requests.items():
        doi, given, answer = args["doi"].lower(), args["title"], responses[i]
        row = works[doi]
        if row == 404:
            assert doi in answer and "нет работы" in answer
        else:
            assert " | ".join(row[:6]) in answer
            assert old_match(given, row[3]) == answer.startswith("название совпадает")
        match = re.search(r"цитирований (\d+)", answer)
        questions.append(dict(id=i, doi=doi, title=given, date=answer[-10:], chars=len(answer),
                              cited=int(match[1]) if match else None))
    # Порядок списка источников, запросов и ответов — три разные последовательности.
    bibliography = re.findall(r"doi:([^\s]+)", read("refs.md"))
    by_doi = {entry["doi"]: entry for entry in questions}
    assert len(bibliography) == len(by_doi) == 4
    return dict(sample=sample, works=works, questions=[by_doi[s.lower()] for s in bibliography],
                sent=list(requests), order=list(responses))


def test(demo):
    one = demo["sample"]
    line = " | ".join(one["row"])
    assert (one["chars"], one["fields"], len(line)) == (11225, 62, 216)
    frames = demo["questions"]
    assert one["row"][0] != demo["works"][frames[0]["doi"]][0]
    assert all(q["date"] == "2026-11-30" for q in frames)
    assert frames[0]["chars"] == 225 and frames[0]["cited"] == 375
    assert one["date"] == "2026-12-11"
    record = demo["works"][frames[0]["doi"]]
    assert record[-1] == "цитирований 414"
    replay = "название совпадает\n" + " | ".join(record) + "\nисточник: OpenAlex, " + one["date"] + " (запись)"
    assert len(replay) == 234
    assert demo["sent"] == demo["order"] == [4, 2, 3, 5]
    assert [q["id"] for q in frames] == [2, 3, 4, 5]
    print("В одном результате", one["chars"], "знаков, в строке той же работы", len(line))
    result = []
    for question in frames:
        row = demo["works"][question["doi"]]
        result.append(None if row == 404 else title(question["title"]) == title(row[3]))
    assert result == [True, True, None, False]
    assert old_match("Prover", "Another Prover") and title("Prover") != title("Another Prover")
    for num, expected in [("2405.14333", "DeepSeek-Prover"), ("2303.05771", "Automating Method Naming"),
                          ("2310.00656", "LEGO-Prover")]:
        assert demo["works"]["10.48550/arxiv." + num][3].startswith(expected)
    correct = demo["works"]["10.48550/arxiv.2310.00656"]
    assert title(correct[3]) == title(frames[-1]["title"])
    print("Нормализованные заглавия по четырём DOI", result, "LEGO-Prover", correct[5])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--course", type=Path)
    parser.add_argument("--out", type=Path)
    cli = parser.parse_args()
    doc = read_demo(cli.course) if cli.course else json.loads(FILE.read_text(encoding="utf-8"))
    test(doc)
    if cli.out:
        cli.out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif cli.course:
        assert doc == json.loads(FILE.read_text(encoding="utf-8"))

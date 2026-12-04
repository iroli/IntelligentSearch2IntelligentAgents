#!/usr/bin/env python3
"""Оценка агента на размеченных выборках курса. Нужна настоящая модель: ключ Яндекса в .env или другой сервер.

    python3 eval_agent.py --domain editor        16 запросов к положению (лекция 5): нужные записи размечены
    python3 eval_agent.py --domain onegin        16 вопросов к «Онегину» (лекция 7): эталон, ключ, нужная строфа
    python3 eval_agent.py --domain onegin --n 4  первые четыре вопроса

Метрики на вопрос (усредняются по выборке):
  принят      итог проверки verify «принят»; отказ на вопрос без ответа в романе засчитывается отдельно
  попадание   среди ссылок ответа есть хотя бы одна нужная запись или строфа (Hit по ссылкам)
  полнота     доля нужных записей, названных в ссылках ответа (R по ссылкам)
  точность    доля ссылок ответа, которые указывают на нужные записи (P по ссылкам, по разметке выборки)
  ключ        для «Онегина»: ответ содержит ключ эталона (вариант точного совпадения, лекция 7)
  расход      вызовов модели, токенов запроса и ответа, секунд
Результат пишется в runs/eval_<агент>_<время>.json.
"""
import argparse
import contextlib
import csv
import datetime
import io
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ask  # noqa: E402
import llm_p2  # noqa: E402
from verify import cited, final_answer  # noqa: E402


def items(domain):
    if domain == "editor":
        for q in csv.DictReader(open(HERE / "data" / "queries_Aprime.csv", encoding="utf-8")):
            need = [x.split(":")[0] for x in q["релевантные"].split(";") if x]
            yield {"id": q["id"], "вопрос": q["запрос"], "нужные": need, "ключ": None, "без ответа": False}
    else:
        for q in csv.DictReader(open(HERE / "data" / "qa_onegin.csv", encoding="utf-8")):
            yield {"id": q["id"], "вопрос": q["вопрос"], "нужные": q["строфы"].split(";"), "ключ": q["ключ"],
                   "без ответа": q["вид"] == "нет ответа"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["editor", "onegin"], default="editor")
    ap.add_argument("--backend", choices=["yandex", "openai", "ollama"])
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    llm, label = llm_p2.pick_llm(a.backend)
    if llm is None:
        sys.exit(label + ". Оценка без модели не имеет смысла: задайте ключ в .env")
    dom = ask.load_domain(a.domain)
    rows = []
    for k, it in enumerate(items(a.domain)):
        if a.n and k >= a.n:
            break
        with contextlib.redirect_stdout(io.StringIO()):
            rec = ask.run(it["вопрос"], a.domain, llm, label)
        ans = final_answer(rec["messages"])
        refs = cited(ans, dom)
        need = set(it["нужные"])
        hit = bool(need & set(refs))
        row = {"id": it["id"], "вопрос": it["вопрос"], "итог": rec["проверка"]["итог"], "попадание": hit,
               "полнота": round(len(need & set(refs)) / len(need), 3) if need else None,
               "точность": round(len(need & set(refs)) / len(refs), 3) if refs else 0.0,
               "ссылки": refs, "ответ": ans, **rec["расход"]}
        if it["ключ"] is not None:
            refused = rec["проверка"]["итог"] == "отказ"
            row["ключ"] = refused if it["без ответа"] else (not refused and bool(re.search(it["ключ"], ans.lower())))
        rows.append(row)
        print(f"{it['id']}  {row['итог']:9s} попадание {int(hit)}  " + (f"ключ {int(row['ключ'])}  " if "ключ" in row else "")
              + f"вызовов {row['вызовов модели']}  {row['секунд']} с  {it['вопрос'][:60]}", flush=True)
    n = len(rows)
    mean = lambda key: round(sum(float(r[key] or 0) for r in rows) / n, 3)
    summary = {"модель": label, "агент": a.domain, "вопросов": n,
               "принят": mean_bool(rows, "принят"), "отказ": mean_bool(rows, "отказ"),
               "попадание": mean("попадание"), "полнота": mean("полнота"), "точность": mean("точность"),
               "вызовов модели в среднем": mean("вызовов модели"), "секунд в среднем": mean("секунд"),
               "токенов запроса в среднем": mean("токенов запроса")}
    if rows and "ключ" in rows[0]:
        summary["ключ"] = mean("ключ")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    out = HERE / "runs" / f"eval_{a.domain}_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"сводка": summary, "вопросы": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записано:", out)


def mean_bool(rows, value):
    return round(sum(1 for r in rows if r["итог"] == value) / len(rows), 3) if rows else 0.0


if __name__ == "__main__":
    main()

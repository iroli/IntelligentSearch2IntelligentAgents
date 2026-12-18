"""Автоматическая проверка практикума 3: пункты К1–К11, без модели и без сети.

    python3 scripts/check_practicum.py            проверить папку практикума
    python3 scripts/check_practicum.py --fast     без запуска машины вывода (К4 по сохранённым числам)

Пункты К2, К6 и К7 содержат задание студента: своё свойство онтологии с формой SHACL, свой шаблон тестовых вопросов,
свой инструмент сервера. Образец практикума эти части не выполняет и получает по ним «не зачтено».
Зачёт — 7 баллов из 10 (К1 и К11 вместе дают один балл).
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA, ONT, RUNS = ROOT / "data", ROOT / "ontology", ROOT / "runs"
sys.path.insert(0, str(ROOT / "scripts"))

BASE_PROPS = {"учился_на_факультете", "член_организации", "член_семьи", "статус_крови", "вид", "владеет", "владелец",
              "родитель", "ребёнок", "предок", "дед_или_бабушка", "супруг", "брат_или_сестра", "основатель", "декан",
              "привидение_факультета", "гостиная", "входит_в", "находится_в", "штаб", "изобретатель", "глава_романа",
              "действует_в", "упоминается_в", "появляется_в", "действует_в_романе", "ссылается_на"}
BASE_TEMPLATES = {"факультет", "родители", "место", "заклинание", "организация", "первая глава"}
BASE_TOOLS = {"search", "get_entity", "sparql_query", "find_path", "chapter_info", "verify_answer"}
POINTS = {"К1": 0.5, "К2": 1, "К3": 1, "К4": 1, "К5": 1, "К6": 1, "К7": 1, "К8": 1, "К9": 1, "К10": 1, "К11": 0.5}

results = {}


def item(key, ok, text):
    results[key] = bool(ok)
    print(f"  [{'зачтено' if ok else 'не зачтено'}] {key} {text}")


def k1_corpus():
    ps = [json.loads(x) for x in open(DATA / "passages.jsonl", encoding="utf-8")]
    markup = sum(1 for p in ps if "{{" in p["text"] or "[[" in p["text"])
    pm = sum(1 for p in ps if re.search(r"ottermore|Роулинг", p["section"]))
    src = all(p.get("url") and p.get("revid") for p in ps)
    item("К1", len(ps) >= 5000 and markup <= 20 and pm == 0 and src,
         f"корпус: {len(ps)} фрагментов, с остатками разметки {markup}, разделов Pottermore {pm}, у всех источник: {src}")


def k2_ontology():
    from rdflib import Graph, Namespace, RDF, OWL
    HP = Namespace("http://kurs.vmk.msu/hp#")
    SH = Namespace("http://www.w3.org/ns/shacl#")
    onto = Graph().parse(ONT / "hp.ttl")
    g = Graph().parse(DATA / "hp_graph.ttl")
    shapes = Graph().parse(ONT / "hp_shapes.ttl")
    declared = {str(p).split("#")[-1] for t in (OWL.ObjectProperty, OWL.DatatypeProperty) for p in onto.subjects(RDF.type, t)}
    data_props = {"номер", "год_издания", "пол", "родился", "умер", "формула", "эффект", "патронус"}
    new = sorted(declared - BASE_PROPS - data_props)
    shaped = {str(o).split("#")[-1] for o in shapes.objects(None, SH.path)}
    counts = {p: len(list(g.subject_objects(HP[p]))) for p in new}
    good = [p for p in new if counts[p] >= 10 and p in shaped]
    item("К2", bool(good), f"своё свойство онтологии с ≥10 тройками и формой SHACL: {good or 'нет'} (новые свойства: {counts or 'нет'})")


def k3_shacl():
    from pyshacl import validate
    from rdflib import Graph
    ok, _, text = validate(Graph().parse(DATA / "hp_graph.ttl"), shacl_graph=Graph().parse(ONT / "hp_shapes.ttl"),
                           ont_graph=Graph().parse(ONT / "hp.ttl"), inference="rdfs", advanced=True)
    n = text.count("Constraint Violation")
    item("К3", ok, f"граф соответствует формам SHACL: {ok}" + ("" if ok else f", нарушений {n}"))


def k4_reasoner(fast):
    if not fast:
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_graph.py")], capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            item("К4", False, "машина вывода: " + (r.stderr.strip().splitlines() or ["ошибка"])[-1][:200])
            return
    nums = json.loads((DATA / "graph_numbers.json").read_text(encoding="utf-8"))
    gb = nums.get("дедушки_бабушки", {})
    ok = nums.get("выведено_троек", 0) > 1000 and gb.get("совпало", 0) >= 30
    item("К4", ok, f"Pellet: онтология непротиворечива, выведено {nums.get('выведено_троек')} троек, "
                   f"дедушек и бабушек совпало с вики {gb.get('совпало')} из {gb.get('в_вики')}")


def k5_search():
    res = {m: r for m, r in json.loads((DATA / "search_numbers.json").read_text(encoding="utf-8")).items() if not m.startswith("_")}
    have = set(res)
    ok = {"words", "graph", "hybrid"} <= have and res["hybrid"]["все"]["R@5"] >= res["words"]["все"]["R@5"]
    item("К5", ok, "каналы " + ", ".join(sorted(have)) + "; R@5: " +
         ", ".join(f"{m} {r['все']['R@5']:.2f}" for m, r in res.items()) + "; гибрид не хуже слов")


def k6_eval():
    qs = [json.loads(x) for x in open(DATA / "eval_questions.jsonl", encoding="utf-8")]
    tpl = {q["template"] for q in qs}
    new = sorted(tpl - BASE_TEMPLATES)
    n_new = sum(1 for q in qs if q["template"] in new)
    ok = len(qs) >= 150 and new and n_new >= 10 and all(q["gold"] for q in qs)
    item("К6", ok, f"тестовая выборка: {len(qs)} вопросов, свой шаблон: {new or 'нет'} ({n_new} вопросов)")


def server():
    from mcp_client import MCPError, StdioClient
    c = StdioClient([sys.executable, str(ROOT / "scripts" / "kg_server.py")], stderr=subprocess.DEVNULL, cwd=str(ROOT))
    return c, MCPError


def k7_server():
    c, MCPError = server()
    version = c.connect()
    tools = {t["name"] for t in c.list_tools()}
    try:
        c.call_tool("нет_такого", {})
        code = None
    except MCPError as e:
        code = str(e).split(":")[0]
    new = sorted(tools - BASE_TOOLS)
    ok = version == "2026-07-28" and BASE_TOOLS <= tools and new and code == "-32602"
    item("К7", ok, f"сервер: версия {version}, инструментов {len(tools)}, свой инструмент: {new or 'нет'}, неизвестный инструмент даёт {code}")
    return c


def k8_sparql(c):
    def err(q):
        r = c.call_tool("sparql_query", {"query": q})
        return r.get("isError")
    ok = err("INSERT DATA { hp:a hp:b hp:c }") and err("SELECT * WHERE { SERVICE <http://127.0.0.1:9/> { ?s ?p ?o } }") \
        and not err("SELECT ?n WHERE { hp:Гарри_Поттер rdfs:label ?n }")
    item("К8", ok, "SPARQL только на чтение: изменения и SERVICE отклоняются, SELECT выполняется")


def k9_verify(c):
    def call(name, args):
        r = c.call_tool(name, args)
        return r.get("structuredContent") or json.loads(r["content"][0]["text"])
    r = call("search", {"query": "Кто убил Альбуса Дамблдора?", "k": 3})
    tr, pid = r["trace"], r["результаты"][0]["фрагмент"]
    good = call("verify_answer", {"answer": f"Альбуса Дамблдора убил Северус Снегг [{pid}].", "trace": tr})["итог"]
    bad = call("verify_answer", {"answer": "Его убил Сириус Блэк [Глава_6_99#1].", "trace": tr})["итог"]
    ref = call("verify_answer", {"answer": "В данных ответа нет.", "trace": tr})["итог"]
    item("К9", (good, bad, ref) == ("принят", "отклонён", "отказ"), f"проверка ответа: {good}, {bad}, {ref}")


def k10_goose():
    runs = sorted(RUNS.glob("goose_*.txt"))
    texts = [r.read_text(encoding="utf-8", errors="ignore") for r in runs]
    verified = sum(1 for t in texts if "verify_answer" in t)
    refusal = any("В данных ответа нет" in t for t in texts)
    item("К10", len(runs) >= 2 and verified >= 1 and refusal,
         f"сессии Goose: {len(runs)}, с вызовом verify_answer {verified}, с отказом «В данных ответа нет»: {refusal}")


def k11_report():
    p = ROOT / "REPORT.md"
    t = p.read_text(encoding="utf-8") if p.exists() else ""
    need = ["онтолог", "SHACL", "поиск", "MCP", "паттерн", "памят", "Goose"]
    have = [w for w in need if w.lower() in t.lower()]
    item("К11", len(t.split()) >= 300 and len(have) == len(need), f"отчёт REPORT.md: слов {len(t.split())}, разделы: {have}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    print("Проверка практикума 3")
    for fn in (k1_corpus, k2_ontology, k3_shacl, lambda: k4_reasoner(a.fast), k5_search, k6_eval):
        try:
            fn()
        except Exception as e:
            name = getattr(fn, "__name__", "К4")
            item(name.split("_")[0].upper().replace("K", "К") if name.startswith("k") else "К4", False, f"ошибка: {e}")
    try:
        c = k7_server()
        k8_sparql(c)
        k9_verify(c)
    except Exception as e:
        for k in ("К7", "К8", "К9"):
            results.setdefault(k, False)
        print("  сервер:", e)
    k10_goose()
    k11_report()
    score = sum(POINTS[k] for k, ok in results.items() if ok)
    print(f"\nПунктов зачтено: {sum(results.values())} из {len(POINTS)}. Баллов: {score:g} из 10. "
          f"{'Зачтено' if score >= 7 else 'Не зачтено'}.")


if __name__ == "__main__":
    main()

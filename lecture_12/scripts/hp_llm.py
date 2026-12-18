"""Темы практикума 3, которым нужна языковая модель (yandexgpt-5.1 через llm_p3.py: кэш, журнал, потолок расхода).

  llm_extract()        извлечение троек из текста моделью (лекция 4, лекция о GraphRAG); сверка с графом и с шаблонами;
  llm_summaries()      сводки сообществ, написанные моделью, и глобальный ответ по ним (GraphRAG);
  llm_judge()          модель-судья для ответов текстового и графового пути; согласие судьи с точным совпадением (лекция 7);
  llm_rerank()         переранжирование списком: модель упорядочивает первые восемь фрагментов гибрида (лекция 8);
  llm_memory_summary() реферирование рабочей памяти моделью: сохранилось ли условие пользователя (лекция 10).
Повторный прогон берёт ответы из data/llm_cache.json и токенов не тратит; P3_OFFLINE=1 запрещает настоящие вызовы.
"""
import collections
import json
import pathlib
import random
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import hp_search as S  # noqa: E402
import llm_p3 as L  # noqa: E402

HOUSES = ["Гриффиндор", "Слизерин", "Когтевран", "Пуффендуй"]


def ask(prompt, stage, max_tokens=500, system="Ты точный помощник. Отвечай по-русски, только по данному тексту."):
    m = L.chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}], stage, max_tokens=max_tokens)
    return (m.get("content") or "").strip()


def _json(text):
    m = re.search(r"\[.*\]|\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except Exception:
        return None


# ------------------------------------------------------------------ извлечение троек

def llm_extract(n=20, seed=3):
    """Первые фрагменты статей о персонажах с известным факультетом или родителями: модель выписывает тройки
    «учился_на_факультете», «родитель», «член_организации»; сверка с графом — точность и полнота по каждому отношению."""
    st = S._load()
    gold = collections.defaultdict(lambda: collections.defaultdict(set))
    for x, h in S.sparql("SELECT ?x ?h WHERE { ?x hp:учился_на_факультете ?h }", limit=5000):
        gold[x]["учился_на_факультете"].add(h)
    for x, p in S.sparql("SELECT ?x ?p WHERE { ?x hp:родитель ?p }", limit=5000):
        gold[x]["родитель"].add(p)
    for x, o in S.sparql("SELECT ?x ?o WHERE { ?x hp:член_организации ?o . ?o a hp:Организация }", limit=5000):
        gold[x]["член_организации"].add(o)
    people = [t for t in gold if len(gold[t]) >= 2 and st["by_source"].get(next((e["id"] for e in st["entities"].values() if e["title"] == t), ""), [])]
    random.Random(seed).shuffle(people)
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    examples = []
    for name in people[:n]:
        eid = next(e["id"] for e in st["entities"].values() if e["title"] == name)
        text = " ".join(st["passages"][i]["text"] for i in st["by_source"][eid][:2])[:2500]
        prompt = (f"Текст о персонаже «{name}»:\n{text}\n\nВыпиши факты о персонаже «{name}» в виде JSON-списка объектов "
                  '{"отношение": "...", "объект": "..."}. Отношения: учился_на_факультете (факультет Хогвартса), '
                  "родитель (имя и фамилия отца или матери), член_организации (название организации). Только факты из текста, "
                  "без пояснений.")
        got = _json(ask(prompt, "извлечение", max_tokens=400)) or []
        pred = collections.defaultdict(set)
        for t in got if isinstance(got, list) else []:
            if isinstance(t, dict) and t.get("отношение") in ("учился_на_факультете", "родитель", "член_организации"):
                pred[t["отношение"]].add(str(t.get("объект", "")).strip())
        for rel in ("учился_на_факультете", "родитель", "член_организации"):
            g_stems = {frozenset(S._load()["pipe"](v)) for v in gold[name][rel]}
            for v in pred[rel]:
                ok = any(frozenset(S._load()["pipe"](v)) >= g or g >= frozenset(S._load()["pipe"](v)) for g in g_stems if g)
                tp[rel] += ok
                fp[rel] += not ok
            fn[rel] += sum(1 for g in g_stems if not any(frozenset(S._load()["pipe"](v)) >= g or g >= frozenset(S._load()["pipe"](v)) for v in pred[rel]))
        examples.append({"персонаж": name, "извлечено": {k: sorted(v) for k, v in pred.items()},
                         "в_графе": {k: sorted(v) for k, v in gold[name].items()}})
    res = {rel: {"точность": round(tp[rel] / max(1, tp[rel] + fp[rel]), 3), "полнота": round(tp[rel] / max(1, tp[rel] + fn[rel]), 3)}
           for rel in ("учился_на_факультете", "родитель", "член_организации")}
    return {"персонажей": min(n, len(people)), "по_отношениям": res, "примеры": examples[:3]}


# ------------------------------------------------------------------ сводки сообществ

def llm_summaries(question="Какие главные противоборствующие стороны есть в романах?"):
    import hp_extras as X
    st = S._load()
    out = []
    for c in X.communities():
        titles = [st["chapter_by_id"][x]["title"] for x in c["главы"][:8]]
        prompt = (f"Группа персонажей романов о Гарри Поттере, которые часто действуют в одних главах.\nЧлены: {', '.join(c['ядро'] + [st['entities'][m]['title'] for m in c['члены'][:15] if st['entities'][m]['title'] not in c['ядро']][:7])}.\n"
                  f"Главы, где группа в сборе: {'; '.join(titles)}.\nНапиши сводку группы в 2–3 предложениях: кто в неё входит и какую сюжетную линию она представляет.")
        out.append({"id": c["id"], "сводка_списком": c["сводка"][:200], "сводка_модели": ask(prompt, "сводки", max_tokens=250)})
    ctx = "\n".join(f"Сообщество {s['id']}: {s['сводка_модели']}" for s in out)
    answer = ask(f"Сводки сообществ персонажей:\n{ctx}\n\nВопрос ко всему корпусу: {question}\nОтветь по сводкам в 3–4 предложениях, "
                 "указывая номера сообществ в квадратных скобках.", "глобальный ответ", max_tokens=350)
    return {"сводки": out, "вопрос": question, "глобальный_ответ": answer}


# ------------------------------------------------------------------ модель-судья

def llm_judge(n=24, seed=4):
    """Судья видит вопрос, эталон из графа и ответ кандидата и отвечает «верно» или «неверно». Кандидаты — ответы
    текстового и графового пути (hp_more). Согласие судьи с точным совпадением показывает, где меры расходятся."""
    import hp_more as H
    qs = H.questions()
    random.Random(seed).shuffle(qs)
    rows, agree, n_pairs = [], 0, 0
    for q in qs[:n // 2]:
        gold = " и ".join(q["answer"])
        for path, pred in (("текст", H._extract_from_text(q, S.ranked(q["question"], "hybrid", 5))), ("граф", H._extract_from_graph(q))):
            verdict = ask(f"Вопрос: {q['question']}\nЭталонный ответ: {gold}\nОтвет кандидата: {pred or '(пусто)'}\n\n"
                          "Совпадает ли ответ кандидата с эталоном по смыслу? Лишние верные подробности допустимы. "
                          "Первым словом напиши «верно» или «неверно», затем одну фразу причины.", "судья", max_tokens=80)
            judge = verdict.lower().startswith("верно")
            em = set(H._norm(gold)) <= set(H._norm(pred)) if pred else False
            agree += judge == em
            n_pairs += 1
            rows.append({"вопрос": q["question"], "путь": path, "ответ": pred[:80], "эталон": gold, "судья": judge, "совпадение": em,
                         "причина": verdict[:120]})
    by_path = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by_path[r["путь"]][0] += r["судья"]
        by_path[r["путь"]][1] += 1
    return {"пар": n_pairs, "согласие_судьи_с_совпадением": round(agree / n_pairs, 3),
            "верно_по_судье": {p: round(a / b, 3) for p, (a, b) in by_path.items()},
            "расхождения": [r for r in rows if r["судья"] != r["совпадение"]][:5]}


# ------------------------------------------------------------------ переранжирование моделью

def llm_rerank(n=15, seed=6, depth=8):
    import hp_extras as X
    import hp_more as H
    st = S._load()
    qs = H.questions()
    random.Random(seed).shuffle(qs)
    res = {"гибрид": 0, "перекрёстный_кодировщик": 0, "модель": 0}
    for q in qs[:n]:
        cand = S.ranked(q["question"], "hybrid", depth)
        listing = "\n".join(f"[{i + 1}] {st['by_pid'][p]['title']}: {st['by_pid'][p]['text'][:220]}" for i, p in enumerate(cand))
        reply = ask(f"Вопрос: {q['question']}\nФрагменты:\n{listing}\n\nУпорядочи номера фрагментов от самого полезного для ответа "
                    "к наименее полезному. Ответь только номерами через запятую.", "переранжирование", max_tokens=60)
        order = [int(x) - 1 for x in re.findall(r"\d+", reply) if 0 < int(x) <= len(cand)]
        llm = [cand[i] for i in dict.fromkeys(order)] + [p for p in cand if p not in {cand[i] for i in order}]
        gold = set(q["gold"])
        res["гибрид"] += bool(set(cand[:3]) & gold)
        res["перекрёстный_кодировщик"] += bool(set(X.rerank(q["question"], 3, depth=depth)) & gold)
        res["модель"] += bool(set(llm[:3]) & gold)
    return {"вопросов": n, "R@3": {k: round(v / n, 3) for k, v in res.items()}}


# ------------------------------------------------------------------ реферирование рабочей памяти

def llm_memory_summary():
    import hp_memory as M
    s = M.scripted_session()
    old = s[:-6]
    text = "\n".join(f"{r}: {t[:300]}" for r, t in old)
    summary = ask(f"Ранняя часть диалога с ассистентом:\n{text}\n\nСожми её в 3–4 предложения для памяти ассистента: условия и "
                  "предпочтения пользователя, о чём уже спрашивали.", "сводка памяти", max_tokens=200)
    keeps = bool(re.search(r"(?i)(перв\w+ тр\w+ роман|три\w* перв\w+|первых трёх|1[–-]3)", summary))
    window = [("сводка", summary)] + s[-6:]
    return {"сводка_модели": summary, "условие_сохранено": keeps,
            "токенов_окна": sum(M.tokens(t) for _, t in window), "токенов_полной_истории": sum(M.tokens(t) for _, t in s)}


def run_all():
    out = {"извлечение": llm_extract(), "сводки": llm_summaries(), "судья": llm_judge(), "переранжирование": llm_rerank(),
           "память": llm_memory_summary(), "расход": L.spent()}
    (S.DATA / "llm_numbers.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(run_all(), ensure_ascii=False, indent=1)[:6000])

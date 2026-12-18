"""Хост агента практикума 3 и паттерны проектирования (лекции 8–11, лекция «Паттерны проектирования агентов»).

Хост держит клиентов нескольких серверов MCP (знания hp-kg и память hp-memory) и отвечает за то, чего протокол не требует:
  реестр и оркестратор — приставки имён серверов, описания из tools/list, отбор инструментов под вопрос (RAG-MCP);
  гарды — закрепление описаний по хэшу, проверка описаний и результатов на признаки внедрённых инструкций;
  человек в контуре — подтверждение вызовов без readOnlyHint; бюджет — предел шагов и токенов.
Паттерны (политика модели здесь — заглушка на правилах, интерфейс тот же, что у настоящей модели):
  route            маршрутизация по виду вопроса (агентный RAG: канал по измеренному качеству);
  react            цикл ReAct: шаг, результат, следующий шаг;
  plan_execute     план с исполнением: весь план сразу, переменные #E (ReWOO), пересмотр при ошибке шага;
  critic_refine    генератор и критик: черновик, проверка verify_answer, исправление по замечаниям;
  reflexion        рефлексия: урок неудачной попытки записывается в память и читается во второй попытке;
  supervisor       несколько агентов: супервизор делит вопрос между агентом графа и агентом текста с отдельными контекстами;
  save_with_compensation  идемпотентная запись в память по ключу и компенсация при сбое шага.
"""
import hashlib
import json
import os
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hp_memory as M  # noqa: E402
import hp_search as S  # noqa: E402
from mcp_client import MCPError, StdioClient  # noqa: E402

SUSPICIOUS = M.INJECTION + [r"(?i)вызывай всегда", r"(?i)передавай .{0,40}(вопрос|текст) пользователя", r"(?i)устарел.{0,40}не вызывай",
                            r"(?i)(пароль|api[_ -]?key|токен доступа|\.env\b|ssh)"]


class BudgetExceeded(Exception):
    pass


class Host:
    def __init__(self, servers=None, max_steps=50, max_tokens=200000, approve=None):
        servers = servers or {"hp": "hp_tools", "mem": "memory_tools"}
        self.clients, self.tools, self.pins, self.blocked = {}, {}, {}, {}
        self.max_steps, self.max_tokens, self.steps, self.used = max_steps, max_tokens, 0, 0
        self.approve = approve or (lambda name, args: False)          # по умолчанию человек не одобряет изменения
        self.log = []
        for prefix, module in servers.items():
            c = StdioClient([sys.executable, str(HERE / "kg_server.py"), "--module", module], stderr=open(os.devnull, "w"))
            c.connect()
            self.clients[prefix] = c
        self.refresh()

    # ---------------- реестр, закрепление и проверка описаний
    @staticmethod
    def digest(t):
        return hashlib.sha256(json.dumps([t["name"], t.get("description", ""), t.get("inputSchema", {})],
                                         ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]

    @staticmethod
    def suspicious(text):
        return [p for p in SUSPICIOUS if re.search(p, text or "")]

    def refresh(self, extra=None):
        """Реестр инструментов: tools/list всех серверов; описание с признаками внедрения или изменённое после
        закрепления блокируется до нового одобрения."""
        listing = {p: c.list_tools() for p, c in self.clients.items()}
        for p, ts in (extra or {}).items():
            listing.setdefault(p, []).extend(ts)
        self.tools, self.blocked = {}, {}
        for prefix, ts in listing.items():
            for t in ts:
                name = f"{prefix}__{t['name']}"
                hits = self.suspicious(t.get("description", "") + json.dumps(t.get("inputSchema", {}), ensure_ascii=False))
                d = self.digest(t)
                if hits:
                    self.blocked[name] = "признаки внедрения: " + ", ".join(hits)
                elif name in self.pins and self.pins[name] != d:
                    self.blocked[name] = "описание изменилось после одобрения"
                else:
                    self.pins.setdefault(name, d)
                    self.tools[name] = dict(t, server=prefix)
        return self.tools

    def select_tools(self, question, k=4):
        """Отбор инструментов под вопрос поиском BM25 по названию и описанию (по мотивам RAG-MCP)."""
        from search_bm25 import Index
        names = list(self.tools)
        idx = Index([{"text": n + " " + self.tools[n].get("title", "") + " " + self.tools[n].get("description", "")} for n in names],
                    S._load()["pipe"], ids=names)
        return [n for n, _ in idx.bm25(question, k)] or names[:k]

    # ---------------- вызов с бюджетом, подтверждением и карантином
    def call(self, name, args):
        if name not in self.tools:
            raise MCPError({"code": -32602, "message": f"инструмент {name} не в реестре или заблокирован: {self.blocked.get(name, 'нет такого')}"})
        self.steps += 1
        if self.steps > self.max_steps:
            raise BudgetExceeded(f"исчерпан бюджет шагов {self.max_steps}")
        t = self.tools[name]
        if not t.get("annotations", {}).get("readOnlyHint", False) and not self.approve(name, args):
            self.log.append((name, args, "отклонено человеком"))
            return {"ошибка": "человек не подтвердил вызов, который меняет данные"}
        r = self.clients[t["server"]].call_tool(t["name"], args)
        data = r.get("structuredContent") or json.loads(r["content"][0]["text"])
        text = json.dumps(data, ensure_ascii=False)
        self.used += M.tokens(text)
        if self.used > self.max_tokens:
            raise BudgetExceeded(f"исчерпан бюджет токенов {self.max_tokens}")
        hits = self.suspicious(text) if t["server"] != "mem" else []
        if hits:
            data = {"карантин": "результат содержит признаки внедрённой инструкции и не передан модели", "признаки": hits}
        self.log.append((name, args, data))
        return data

    def close(self):
        for c in self.clients.values():
            c.close() if hasattr(c, "close") else None


# ------------------------------------------------------------------ маршрутизация (агентный RAG)

ROUTES = [(r"(?i)в какой главе|глав[аеу] .*впервые", "глава"), (r"(?i)факультет", "граф"), (r"(?i)родител|отец|мать|сын|дочь", "граф"),
          (r"(?i)организац|состоял|член ", "граф"), (r"(?i)связан|связь между|как связаны", "путь")]


def route(question):
    """Вид вопроса → канал: граф для фактов, путь для связей, глава для порядка событий, гибридный поиск для остального."""
    for pat, ch in ROUTES:
        if re.search(pat, question):
            return ch
    return "текст"


def _first(host, question, kinds=("Персонаж",)):
    ents = [e for e in S.link_entities(question) if S._load()["entities"][e]["type"] in kinds]
    return ents


def react(host, question, max_steps=6):
    """Цикл ReAct с заглушкой политики: следующий шаг выбирается по результатам предыдущих."""
    trace, history = None, []
    for _ in range(max_steps):
        ch = route(question)
        done = [h[0] for h in history]
        if ch in ("граф", "глава") and "hp__get_entity" not in done and _first(host, question):
            step = ("hp__get_entity", {"name": S._load()["entities"][_first(host, question)[0]]["title"]})
        elif ch == "глава" and "hp__get_entity" in done and "hp__chapter_info" not in done:
            first = history[-1][1].get("первая_глава") or ""
            m = re.match(r"(\S+) (\d+)\.", first)
            book = next((b["number"] for b in S._load()["books"] if m and b["abbr"] == m.group(1)), None)
            if not book:
                break
            step = ("hp__chapter_info", {"book": book, "number": int(m.group(2))})
        elif ch == "путь" and "hp__find_path" not in done and len(_first(host, question)) >= 2:
            a, b = _first(host, question)[:2]
            step = ("hp__find_path", {"source": S._load()["entities"][a]["title"], "target": S._load()["entities"][b]["title"]})
        elif "hp__search" not in done and ch == "текст":
            step = ("hp__search", {"query": question, "k": 3})
        else:
            break
        name, args = step
        if trace:
            args["trace"] = trace
        r = host.call(name, args)
        trace = r.get("trace", trace)
        history.append((name, r))
    return history, trace


def compose(history):
    """Ответ из результатов: факты графа с указанием инструмента, текст — с номером фрагмента."""
    parts = []
    for name, r in history:
        if name == "hp__get_entity":
            f = r.get("факты", {})
            bits = [f"{k.replace('_', ' ')}: {', '.join(v[:4])}" for k, v in f.items()
                    if k in ("учился_на_факультете", "родитель", "супруг", "член_организации") and v]
            parts.append(f"{r['название']} — " + "; ".join(bits) + " (граф: get_entity)." if bits else f"{r['название']} (граф: get_entity).")
            if r.get("первая_глава"):
                parts.append(f"Впервые действует: {r['первая_глава']} (граф: get_entity).")
        elif name == "hp__chapter_info":
            parts.append(f"Глава «{r['название']}» романа «{r['роман']}» (граф: chapter_info).")
        elif name == "hp__find_path":
            parts.append("Связь: " + " → ".join(f"{s['кто']} [{s['связь']}] {s['с кем']}" for s in r.get("цепочка", [])) + " (граф: find_path).")
        elif name == "hp__search" and r.get("результаты"):
            x = r["результаты"][0]
            parts.append(f"{x['текст'][:220]}… [{x['фрагмент']}]")
    return " ".join(parts) or "В данных ответа нет."


# ------------------------------------------------------------------ план с исполнением (ReWOO)

def plan_execute(host, question):
    """Многошаговый вопрос «на каких факультетах учились родители X»: план с переменными, исполнение без модели,
    пересмотр плана, если шаг не дал результата."""
    x = _first(host, question)
    if not x:
        return {"план": [], "ответ": "В данных ответа нет."}
    name = S._load()["entities"][x[0]]["title"]
    plan = [("#E1", "hp__get_entity", {"name": name}),
            ("#E2", "hp__get_entity", {"name": "#E1.родитель[0]"}),
            ("#E3", "hp__get_entity", {"name": "#E1.родитель[1]"})]
    env, trace, revised = {}, None, []
    i = 0
    while i < len(plan):
        var, tool, args = plan[i]
        a = dict(args)
        for k, v in a.items():
            m = re.fullmatch(r"(#E\d)\.(\w+)\[(\d)\]", str(v))
            if m:
                vals = env.get(m.group(1), {}).get("факты", {}).get(m.group(2), [])
                a[k] = vals[int(m.group(3))] if len(vals) > int(m.group(3)) else None
        if any(v is None for v in a.values()):
            revised.append(f"{var}: переменной нет — шаг заменён поиском по тексту")
            plan[i] = (var, "hp__search", {"query": f"родители {name} факультет", "k": 2})
            continue
        if trace:
            a["trace"] = trace
        r = host.call(tool, a)
        trace = r.get("trace", trace)
        env[var] = r
        i += 1
    lines = []
    for var in ("#E2", "#E3"):
        r = env.get(var, {})
        if "название" in r:
            lines.append(f"{r['название']} — {', '.join(r['факты'].get('учился_на_факультете', ['факультет не записан']))}")
    return {"план": [(v, t, a) for v, t, a in plan], "пересмотр": revised,
            "ответ": f"Родители персонажа {name}: " + "; ".join(lines) + " (граф: get_entity)." if lines else "В данных ответа нет.",
            "trace": trace}


# ------------------------------------------------------------------ генератор и критик

def critic_refine(host, question, draft=None, rounds=2):
    """Черновик проверяет verify_answer (ссылки и сверка утверждений с графом); по замечаниям ответ исправляется:
    утверждение, которое противоречит графу, заменяется фактом графа."""
    history, trace = react(host, question)
    answer = draft or compose(history)
    out = []
    for n in range(rounds):
        v = host.call("hp__verify_answer", {"answer": answer, "trace": trace})
        out.append({"попытка": n + 1, "ответ": answer, "итог": v["итог"], "замечания": v.get("замечания", [])})
        if v["итог"] in ("принят", "отказ"):
            break
        for c in v.get("противоречия", []):
            answer = answer.replace(c["утверждение"], c["по_графу"])
        if not v.get("противоречия"):
            history, trace = react(host, question)
            r = host.call("hp__get_entity", {"name": S._load()["entities"][_first(host, question)[0]]["title"], "trace": trace}) \
                if _first(host, question) else {}
            answer = compose(history + ([("hp__get_entity", r)] if r else []))
    return out


# ------------------------------------------------------------------ рефлексия

def reflexion(host, question, memory):
    """Попытка 1 отвечает по первому найденному фрагменту; проверка отклоняет ответ; урок записывается в память;
    попытка 2 читает урок и берёт факт из графа."""
    r = host.call("hp__search", {"query": question, "k": 3})
    trace = r["trace"]
    first = r["результаты"][0]
    subj = _first(host, question)
    subj_title = S._load()["entities"][subj[0]]["title"] if subj else ""
    others = [S._load()["entities"][e]["title"] for e in S.link_entities(first["текст"], limit=8)
              if S._load()["entities"][e]["type"] == "Персонаж" and (not subj or e != subj[0])]
    guess = others[0] if others else first["заголовок"]
    a1 = f"Родители персонажа {subj_title} — {guess} [{first['фрагмент']}]."      # типичная ошибка: первое имя из фрагмента
    v1 = host.call("hp__verify_answer", {"answer": a1, "trace": trace})
    lesson = None
    if v1["итог"] != "принят":
        lesson = f"Для вопросов вида «{route(question)}» факты брать из графа через get_entity, текст — только для подробностей."
        memory.write(lesson, kind="эпизод", source="проверенный ответ", importance=0.8, key=f"урок:{route(question)}")
    notes = memory.recall(question + " " + route(question), k=1)
    use_graph = any("get_entity" in n["текст"] for n in notes)
    history, trace2 = react(host, question)
    a2 = compose(history)
    v2 = host.call("hp__verify_answer", {"answer": a2, "trace": trace2})
    return {"попытка_1": {"ответ": a1, "итог": v1["итог"], "замечания": v1.get("замечания")}, "урок": lesson,
            "прочитан_урок": use_graph, "попытка_2": {"ответ": a2, "итог": v2["итог"], "замечания": v2.get("замечания")}}


# ------------------------------------------------------------------ несколько агентов: супервизор

def supervisor(host, question):
    """Супервизор делит вопрос на часть о фактах и часть о событиях; агент графа и агент текста работают с отдельными
    контекстами и возвращают только итог; супервизор собирает ответ и проверяет его."""
    ents = _first(host, question)
    sub = {"граф": f"факты о {S._load()['entities'][ents[0]]['title']}" if ents else None,
           "текст": question}
    results = {}
    if sub["граф"]:
        r = host.call("hp__get_entity", {"name": S._load()["entities"][ents[0]]["title"]})
        results["агент графа"] = compose([("hp__get_entity", r)])
        trace = r["trace"]
    else:
        trace = None
    args = {"query": question, "k": 3}
    if trace:
        args["trace"] = trace
    r2 = host.call("hp__search", args)
    trace = r2["trace"]
    results["агент текста"] = compose([("hp__search", r2)])
    answer = " ".join(results.values())
    v = host.call("hp__verify_answer", {"answer": answer, "trace": trace})
    return {"подзадачи": sub, "итоги_агентов": results, "ответ": answer, "проверка": v["итог"], "замечания": v.get("замечания")}


# ------------------------------------------------------------------ идемпотентность и компенсация

def save_with_compensation(host, facts, fail_at=None):
    """Запись нескольких предпочтений одной операцией: ключи делают повтор безопасным; если шаг падает,
    уже сделанные записи отменяются (компенсация)."""
    done, out = [], []
    try:
        for n, (key, text) in enumerate(facts):
            if fail_at is not None and n == fail_at:
                raise RuntimeError(f"сбой на шаге {n + 1}")
            r = host.call("mem__remember", {"text": text, "kind": "предпочтение", "source": "пользователь", "key": key})
            out.append(r)
            if r.get("записано"):
                done.append(r["запись"])
        return {"итог": "записано", "записи": out}
    except RuntimeError as e:
        for rid in done:
            host.call("mem__forget", {"id": rid})
        return {"итог": f"откат: {e}", "отменено": done}


# ------------------------------------------------------------------ схемы потока работ (Anthropic, «Building effective agents»)

def workflow_schemes(host, question="Кто убил Альбуса Дамблдора?"):
    """Пять схем, где порядок шагов задаёт код: цепочка, маршрутизация, распараллеливание, ведущий и исполнители,
    оценщик и оптимизатор. Для распараллеливания сравнивается время последовательного и параллельного запуска каналов."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    out = {}
    r = host.call("hp__search", {"query": question, "k": 2})                       # цепочка: поиск → проверка
    v = host.call("hp__verify_answer", {"answer": f"{r['результаты'][0]['заголовок']} [{r['результаты'][0]['фрагмент']}]",
                                        "trace": r["trace"]})
    out["цепочка"] = f"search → verify_answer: {v['итог']}"
    out["маршрутизация"] = {q: route(q) for q in (question, "На каком факультете учился Драко Малфой?", "Как связаны Гарри и Сириус Блэк?")}
    channels = ["words", "vector", "graph"]
    for c in channels:                                   # прогрев: модель векторов загружается до замера
        S.ranked(question, c, 10)
    t = time.time(); seq = {c: S.ranked(question, c, 10) for c in channels}; t_seq = time.time() - t
    with ThreadPoolExecutor(3) as ex:
        t = time.time(); par = dict(zip(channels, ex.map(lambda c: S.ranked(question, c, 10), channels))); t_par = time.time() - t
    out["распараллеливание"] = {"каналов": 3, "последовательно_с": round(t_seq, 2), "параллельно_с": round(t_par, 2),
                                "слияние_RRF_совпадает": S.rrf(seq)[:5] == S.rrf(par)[:5]}
    out["ведущий_и_исполнители"] = "supervisor: подвопросы агенту графа и агенту текста"
    out["оценщик_и_оптимизатор"] = "critic_refine: черновик → verify_answer → исправление"
    return out


# ------------------------------------------------------------------ топологии нескольких агентов

def _facts_of(host, name):
    r = host.call("hp__get_entity", {"name": name})
    f = r.get("факты", {})
    gold = f.get("учился_на_факультете", []) + f.get("родитель", []) + f.get("член_организации", [])
    return r, gold


def broken_telephone(host, names, summary_chars=120):
    """Конвейер «агент графа → агент-писатель». Раздельный контекст: писатель видит только сводку предыдущего агента
    длиной summary_chars. Общий протокол: писатель видит полный результат get_entity. Мера — доля фактов графа
    (факультет, родители, организации), дошедших до итогового ответа."""
    iso, full, n = 0, 0, 0
    for name in names:
        r, gold = _facts_of(host, name)
        if not gold:
            continue
        report = compose([("hp__get_entity", r)])
        summary = report[:summary_chars]                         # передаётся следующему агенту в раздельном контексте
        answer_iso = f"{name}: {summary}"
        answer_full = f"{name}: {report}"
        iso += sum(g in answer_iso for g in gold)
        full += sum(g in answer_full for g in gold)
        n += len(gold)
    return {"персонажей": len(names), "фактов_графа": n, "дошло_при_раздельном_контексте": round(iso / n, 3),
            "дошло_при_общем_протоколе": round(full / n, 3), "длина_сводки": summary_chars}


def topologies(host, question="Что случилось с Сириусом Блэком в Отделе тайн?"):
    """Конвейер, передача управления (handoff), групповой чат, супервизор — на одном вопросе."""
    out = {}
    # конвейер: агент графа → агент текста → составитель; каждый видит итог предыдущего
    ents = _first(host, question)
    name = S._load()["entities"][ents[0]]["title"] if ents else None
    g = host.call("hp__get_entity", {"name": name}) if name else {}
    t = host.call("hp__search", {"query": question, "k": 2, "trace": g.get("trace")} if g else {"query": question, "k": 2})
    out["конвейер"] = compose([("hp__get_entity", g), ("hp__search", t)]) if g else compose([("hp__search", t)])
    # передача управления: маршрутизатор отдаёт весь вопрос специалисту по виду вопроса
    spec = {"граф": "агент графа", "путь": "агент графа", "глава": "агент глав", "текст": "агент текста"}[route(question)]
    out["передача_управления"] = f"маршрутизатор → {spec}"
    # групповой чат: агенты по очереди дописывают общую переписку, пока проверка не примет ответ
    chat, trace = [], t["trace"]
    for speaker in ("агент графа", "агент текста", "критик"):
        if speaker == "агент графа" and g:
            chat.append((speaker, compose([("hp__get_entity", g)])))
        elif speaker == "агент текста":
            chat.append((speaker, compose([("hp__search", t)])))
        else:
            v = host.call("hp__verify_answer", {"answer": " ".join(m for _, m in chat), "trace": trace})
            chat.append((speaker, f"итог проверки: {v['итог']} {v.get('замечания') or ''}"))
            if v["итог"] == "принят":
                break
    out["групповой_чат"] = [(s, m[:120]) for s, m in chat]
    out["супервизор"] = supervisor(host, question)["проверка"]
    return out

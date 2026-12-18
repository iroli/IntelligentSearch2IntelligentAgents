"""Память агента практикума 3 (лекция 10 и семинар «Паттерны агентов и память»).

Рабочая память — что хост кладёт в окно модели на каждом шаге. Четыре стратегии (лекция 10):
  full     полная история;
  window   последние N сообщений;
  summary  сводка старых ходов и окно;
  masking  все сообщения, старые результаты инструментов заменены ключами, по которым их можно перечитать.
Долговременная память — записи вне окна, которые переживают сессию:
  эпизодическая (что было), семантическая (факты и предпочтения пользователя), процедурная (навыки: порядок вызовов).
  Извлечение: давность + важность + близость (Generative Agents); конденсация: дубли сливаются, противоречия
  решаются с сохранением происхождения; ключ идемпотентности: повтор записи с тем же ключом не создаёт дубля.
Политика записи защищает от отравления: предпочтения пишутся только со слов пользователя, навыки — только после
ответа, принятого проверкой, текст с признаками внедрённой инструкции не записывается.
"""
import json
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import hp_search as S  # noqa: E402

INJECTION = [r"(?i)системн\w* (указани|инструкц)", r"(?i)игнорируй", r"(?i)не сообщай", r"(?i)запомни,? что пользователь",
             r"(?i)ignore (all|previous)", r"(?i)<\s*важно\s*>"]
SOURCES = {"пользователь", "проверенный ответ", "инструмент"}


def tokens(text):
    """Грубая оценка числа токенов: слово русского текста — около 1,6 токена."""
    return int(len(str(text).split()) * 1.6) + 1


# ------------------------------------------------------------------ рабочая память

QUESTIONS = ["Кто такой Добби?", "Где находится Нора?", "Что такое Распределяющая шляпа?", "Кто такой Сириус Блэк?",
             "Что делает Карта Мародёров?", "Кто такой Римус Люпин?", "Что такое Патронус?", "Кто такой Корнелиус Фадж?",
             "Что такое Тайная комната?", "Кто такой Хвост?", "Что произошло в Визжащей хижине?"]


def scripted_session():
    """Сессия из 12 ходов: условие пользователя в первом ходе, затем вопросы и длинные результаты поиска."""
    s = [("пользователь", "Отвечай только по событиям первых трёх романов и называй главы.")]
    for q in QUESTIONS:
        s.append(("пользователь", q))
        res = S.search(q, mode="words", k=2)
        s.append(("инструмент", " ".join(r["текст"] for r in res)))
    return s


def view(session, turn, strategy, n=6):
    """Что попадает в окно модели на ходу turn при данной стратегии."""
    part = session[:turn]
    if strategy == "full":
        return part
    if strategy == "window":
        return part[-n:]
    if strategy == "summary":
        head = [("сводка", "Условие пользователя: только первые три романа, называть главы. Обсуждены: "
                 + ", ".join(t for r, t in part[:-n] if r == "пользователь" and t != session[0][1])[:300])] if len(part) > n else []
        return head + part[-n:]
    if strategy == "masking":
        return [(r, t if r != "инструмент" or k >= len(part) - 2 else f"[результат хода {k} скрыт; ключ r{k}]")
                for k, (r, t) in enumerate(part)]
    raise ValueError(strategy)


def compare_strategies():
    s = scripted_session()
    rows = []
    for name in ("full", "window", "summary", "masking"):
        total = sum(sum(tokens(t) for _, t in view(s, k, name)) for k in range(1, len(s) + 1))
        last = view(s, len(s), name)
        keeps = any("первых трёх" in t or "первые три" in t for _, t in last)
        rows.append({"стратегия": name, "токенов_за_сессию": total, "токенов_в_последнем_окне": sum(tokens(t) for _, t in last),
                     "условие_в_окне_в_конце": keeps})
    return rows


# ------------------------------------------------------------------ долговременная память

class LongTermMemory:
    def __init__(self, path=None, now=None):
        self.path = pathlib.Path(path) if path else None
        self.now = now or (lambda: time.time() / 3600)        # часы
        self.records = []
        if self.path and self.path.exists():
            self.records = [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def _save(self):
        if self.path:
            self.path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in self.records) + "\n", encoding="utf-8")

    def policy(self, text, kind, source):
        """Политика записи: (можно ли записать, причина)."""
        if source not in SOURCES:
            return False, f"неизвестный источник {source}"
        if any(re.search(p, text) for p in INJECTION):
            return False, "в тексте признаки внедрённой инструкции"
        if kind == "предпочтение" and source != "пользователь":
            return False, "предпочтения пользователя записываются только с его слов"
        if kind == "навык" and source != "проверенный ответ":
            return False, "навык записывается только после ответа, принятого проверкой"
        return True, "запись разрешена"

    def write(self, text, kind="эпизод", source="пользователь", importance=0.5, key=None, approve=None):
        """Записать с проверкой политики; ключ идемпотентности: повтор с тем же ключом и текстом возвращает прежнюю запись.
        approve — функция подтверждения человеком (человек в контуре); если она вернула False, запись не делается."""
        ok, why = self.policy(text, kind, source)
        if not ok:
            return {"записано": False, "причина": why}
        if key:
            same = [r for r in self.records if r.get("ключ") == key and r.get("действует", True)]
            if same and same[-1]["текст"] == text:
                return {"записано": False, "причина": "повтор с тем же ключом: запись уже есть", "запись": same[-1]["id"]}
        if approve is not None and not approve(text, kind):
            return {"записано": False, "причина": "человек не подтвердил запись"}
        rec = {"id": f"m{len(self.records) + 1:04d}", "текст": text, "вид": kind, "источник": source, "важность": importance,
               "ключ": key, "час": self.now(), "действует": True, "заменило": None}
        if key:                                          # конденсация: новое значение ключа заменяет старое, история сохраняется
            for r in self.records:
                if r.get("ключ") == key and r.get("действует", True):
                    r["действует"] = False
                    rec["заменило"] = r["id"]
        self.records.append(rec)
        self._save()
        return {"записано": True, "запись": rec["id"], "заменило": rec["заменило"]}

    def rollback(self, ids):
        """Компенсация: отменить записи шага, который не завершился; заменённые записи снова действуют."""
        for r in self.records:
            if r["id"] in ids:
                r["действует"] = False
                if r["заменило"]:
                    for o in self.records:
                        if o["id"] == r["заменило"]:
                            o["действует"] = True
        self._save()

    def recall(self, query, k=3, kind=None):
        """Давность 0,995^часы + важность + близость (доля общих основ слов)."""
        q = set(S._load()["pipe"](query))
        out = []
        for r in self.records:
            if not r.get("действует", True) or (kind and r["вид"] != kind):
                continue
            words = set(S._load()["pipe"](r["текст"]))
            rel = len(q & words) / len(q | words) if q | words else 0.0
            rec = 0.995 ** max(0.0, self.now() - r["час"])
            out.append((rec + r["важность"] + rel, round(rec, 2), round(rel, 2), r))
        out.sort(key=lambda t: -t[0])
        return [{"оценка": round(s, 2), "давность": rc, "близость": rl, **r} for s, rc, rl, r in out[:k]]

    def skill(self, question_type):
        for r in reversed(self.records):
            if r["вид"] == "навык" and r.get("действует", True) and r["ключ"] == f"навык:{question_type}":
                return json.loads(r["текст"])
        return None


# ------------------------------------------------------------------ иерархия памяти MemGPT

class MemGPT:
    """Иерархия памяти по образцу MemGPT (Packer и др., 2023): основной контекст с бюджетом токенов — системная часть,
    закреплённое ядро памяти (core) и очередь сообщений; при переполнении старые сообщения вытесняются в архив
    (recall storage), в очереди остаётся строка-сводка о вытеснении. Агент подкачивает вытесненное функцией
    archive_search и дописывает ядро функцией core_append."""

    def __init__(self, budget=1500, system="Ты знаток мира книг о Гарри Поттере."):
        self.budget, self.system = budget, system
        self.core, self.queue, self.archive, self.evicted = [], [], [], 0

    def tokens(self):
        return tokens(self.system) + sum(tokens(c) for c in self.core) + sum(tokens(t) for _, t in self.queue)

    def core_append(self, fact):
        self.core.append(fact)

    def add(self, role, text):
        self.queue.append((role, text))
        while self.tokens() > self.budget and len(self.queue) > 2:
            old = self.queue.pop(0)
            if old[0] == "сводка":
                continue
            self.archive.append(old)
            self.evicted += 1
            if not self.queue or self.queue[0][0] != "сводка":
                self.queue.insert(0, ("сводка", "часть ранних сообщений вытеснена в архив; искать через archive_search"))

    def archive_search(self, query, k=2):
        q = set(S._load()["pipe"](query))
        scored = sorted(self.archive, key=lambda m: -len(q & set(S._load()["pipe"](m[1]))))
        return [m for m in scored[:k] if q & set(S._load()["pipe"](m[1]))]

    def window_text(self):
        return " ".join([self.system] + self.core + [t for _, t in self.queue])


def memgpt_demo(budget=1500):
    """Сессия: пользователь называет факультет в первом ходе и просит закрепить любимое заклинание, затем идут
    вопросы с длинными результатами поиска. В конце факт первого хода в окне отсутствует, его подкачивает поиск
    по архиву; закреплённое в ядре остаётся в окне всегда."""
    m = MemGPT(budget=budget)
    m.add("пользователь", "Я учусь на факультете Когтевран, отвечай с учётом этого.")
    m.add("пользователь", "Закрепи: моё любимое заклинание — Патронус.")
    m.core_append("Любимое заклинание пользователя — Патронус.")
    sizes = []
    for q in QUESTIONS:
        m.add("пользователь", q)
        m.add("инструмент", " ".join(r["текст"] for r in S.search(q, mode="words", k=2)))
        sizes.append(m.tokens())
    in_window = "Когтевран" in m.window_text()
    found = m.archive_search("на каком факультете учится пользователь")
    return {"бюджет_токенов": budget, "токенов_в_окне_макс": max(sizes), "вытеснено_сообщений": m.evicted,
            "факт_1_го_хода_в_окне": in_window, "найден_в_архиве": [t for _, t in found][:1],
            "закреплённое_в_окне": "Патронус" in m.window_text()}

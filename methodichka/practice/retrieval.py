"""Прозрачный расчёт выдачи и метрик для глав 6–10. Нужен только Python."""
import csv
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
FILES = {
    "review": ("corpus_Aprime_standards.csv", "queries_Aprime.csv"),
    "geometry": ("corpus_A_planimetry.csv", "queries_A.csv"),
    "onegin": ("onegin_stanzas.csv", "queries_onegin.csv"),
    "credit": ("credit/corpus.csv", "credit/queries.csv"),
}
# Точная версия из lecture_5/search_bm25.py, включая «её» и «нём».
STOP = frozenset("""и в во на с со к ко по о об от для до из за над под при про без через у а но
или же ли бы то это этот эта эти тот та те так как что чем кто где когда который которая
которые своего свои своих его её их ему ей им их них нём ней""".split())


def tokens(text):
    return re.findall(r"\d+(?:\.\d+)+|[а-яa-z0-9]+", text.lower().replace("ё", "е"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as fp:
        entries = list(csv.DictReader(fp))
    ids = [r["id"] for r in entries]
    if not entries or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Проверьте число строк и уникальность id в {path}")
    return entries


def load(name="review", folder=None):
    """Возвращает упорядоченные словари документов, вопросов с оценками и весов полей."""
    corpus, sample = ((DATA / f for f in FILES[name]) if folder is None else
                      (Path(folder) / "corpus.csv", Path(folder) / "queries.csv"))
    body = "текст" if name == "onegin" else "формулировка"
    weights = {"название": 2.0, body: 1.0}
    docs = {r["id"]: {f: r[f] for f in weights} for r in read_csv(corpus)}
    sample_rows = {}
    for r in read_csv(sample):
        grades = {}
        for part in r["релевантные"].split(";"):
            doc, grade = (s.strip() for s in part.split(":"))
            if doc not in docs or doc in grades or grade not in {"1", "2"}:
                raise ValueError(f"Ошибка в разметке {r['id']}, {part}")
            grades[doc] = int(grade)
        sample_rows[r["id"]] = (r["запрос"], grades)
    return docs, sample_rows, weights


@lru_cache(maxsize=1)
def table():
    with (DATA / "snowball.tsv").open(encoding="utf-8", newline="") as src:
        return dict(csv.reader(src, delimiter="\t"))


@lru_cache(maxsize=1)
def live_stemmer():
    try:
        from nltk.stem.snowball import RussianStemmer
    except ImportError as exc:
        raise RuntimeError("Для новых слов вне таблицы нужен пакет nltk.") from exc
    return RussianStemmer()


@lru_cache(maxsize=20000)
def stem(word):
    if word in table():
        return table()[word]
    return live_stemmer().stem(word)


def analyse(text, stage=2):
    """0 — токены, 1 — фильтр, 2 — основы, 3 — повторный фильтр по основам."""
    if stage not in range(4):
        raise ValueError(stage)
    words = tokens(text)
    if stage >= 1:
        words = [w for w in words if w not in STOP]
    if stage >= 2:
        words = [stem(w) for w in words]
    if stage == 3:
        blocked = {stem(w) for w in STOP}
        words = [w for w in words if w not in blocked]
    return words


class Index:
    def __init__(self, docs, weights, stage=2, pipe=None):
        self.pipe = pipe or (lambda text: analyse(text, stage))
        self.n = len(docs)
        if not self.n or not weights or min(weights.values()) <= 0:
            raise ValueError("Нужны документы и положительные веса полей")
        self.order = {d: i for i, d in enumerate(docs)}
        self.weights = weights
        self.fields = {}
        self.length = {}
        self.lengths = {}
        self.inv = defaultdict(dict)
        self.freq = {}
        for d, record in docs.items():
            self.fields[d] = {f: Counter(self.pipe(record[f])) for f in weights}
            self.lengths[d] = {f: sum(tf.values()) for f, tf in self.fields[d].items()}
            total = Counter()
            for counts in self.fields[d].values():
                total.update(counts)
            self.freq[d] = total
            self.length[d] = sum(total.values())
            for w, count in total.items():
                self.inv[w][d] = count
        self.avg = sum(self.length.values()) / self.n
        self.avgs = {f: sum(v[f] for v in self.lengths.values()) / self.n for f in weights}
        self.idf = {w: math.log(self.n / len(p)) for w, p in self.inv.items()}
        self.idf_b = {w: math.log(1 + (self.n - len(p) + .5) / (len(p) + .5))
                      for w, p in self.inv.items()}

    def intersection(self, text):
        lists = [set(self.inv.get(w, {})) for w in self.pipe(text)]
        return sorted(set.intersection(*lists), key=self.order.get) if lists else []

    def vector(self, counts):
        return {w: n * self.idf.get(w, 0) for w, n in counts.items()}

    @staticmethod
    def norm(vec):
        return math.sqrt(sum(x * x for x in vec.values())) or 1.0

    def contribution(self, w, d, method, k1, b):
        """Вклад одного вхождения терма запроса из списка inv[w]."""
        length_factor = 1.0
        if method == "bm25":
            freq = self.inv[w][d]
            length_factor = 1 - b + b * self.length[d] / self.avg
        else:
            freq = 0.0
            for f, weight in self.weights.items():
                hits = self.fields[d][f][w]
                if hits:
                    size = self.lengths[d][f]
                    freq += weight * hits / (1 - b + b * size / self.avgs[f])
        return self.idf_b[w] * freq * (k1 + 1) / (freq + k1 * length_factor)

    def explain(self, text, d, method="bm25", k1=1.5, b=.75):
        if method not in {"bm25", "bm25f"}:
            raise ValueError(method)
        parts = Counter()
        for w in self.pipe(text):
            if d in self.inv.get(w, {}):
                parts[w] += self.contribution(w, d, method, k1, b)
        return dict(parts)

    def search(self, text, method="bm25f", k=10, k1=1.5, b=.75):
        if method not in {"bm25", "bm25f", "tfidf"} or k < 1 or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Проверьте название метода, k, k1 и b")
        scores = defaultdict(float)
        words = self.pipe(text)
        if method == "tfidf":
            q = self.vector(Counter(words))
            size = self.norm(q)
            for d, counts in self.freq.items():
                v = self.vector(counts)
                scores[d] = sum(q[w] * v.get(w, 0.) for w in q) / (size * self.norm(v))
        else:
            for w in words:
                for d in self.inv.get(w, {}):
                    scores[d] += self.contribution(w, d, method, k1, b)
        rank = sorted(scores, key=lambda d: (-scores[d], self.order[d]))
        return [(d, round(scores[d], 3)) for d in rank[:k] if scores[d] > 0]


def ids(results):
    return [doc for doc, score in results]


def ndcg(ranked, grades, k):
    def dcg(gains):
        return sum(g / math.log2(i + 1) for i, g in enumerate(gains[:k], 1))
    ideal = dcg(sorted(grades.values(), reverse=True))
    return dcg([grades.get(x, 0) for x in ranked]) / ideal if ideal else 0.0


def metrics(ranked, grades, k=5, limit=10):
    """Все метрики считаются по списку, обрезанному до limit. AP делится на все ответы."""
    if k < 1 or limit < k or len(set(ranked)) != len(ranked):
        raise ValueError("Проверьте глубину выдачи и повторы документов")
    top = ranked[:limit]
    total = sum(g > 0 for g in grades.values())
    pos = [i for i, d in enumerate(top, 1) if grades.get(d, 0) > 0]
    hits = sum(p <= k for p in pos)
    ap = sum(count / p for count, p in enumerate(pos, 1))
    return (hits / k, hits / total if total else 0., 1 / pos[0] if pos else 0.,
            ap / total if total else 0., ndcg(top, grades, limit))


def evaluate(rankings, questions, k=5, limit=10):
    """По строке на каждый вопрос, включая вопросы с пустой выдачей."""
    if set(rankings) != set(questions) or not questions:
        raise ValueError("Нужна выдача на каждый вопрос из той же выборки")
    rows = [metrics(rankings[q], rel, k, limit) for q, (_, rel) in questions.items()]
    return tuple(round(sum(col) / len(rows), 3) for col in zip(*rows))

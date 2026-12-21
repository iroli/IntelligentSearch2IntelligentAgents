"""Чтение учебных матриц NumPy без сторонних пакетов. Поддержаны два типа и порядок C."""
import ast
import hashlib
import json
import math
import struct
import sys
from array import array
from functools import lru_cache
from operator import mul

from retrieval import DATA, load, metrics

ROOT = DATA / "vectors"


@lru_cache(maxsize=1)
def inventory():
    return json.loads((ROOT / "order.json").read_text(encoding="utf-8"))


def checked(path, sha):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != sha:
        raise ValueError(f"Файл изменился. Проверьте порядок строк и версию {path.name}")
    return content


@lru_cache(maxsize=16)
def matrix(name, file):
    # Принимаем только известные файлы, без pickle и объектов произвольного типа.
    info = inventory()[name]["matrices"][file]
    raw = checked(ROOT / file, info["sha256"])
    if raw[:8] != b"\x93NUMPY\x01\x00":
        raise ValueError("Ожидается NPY версии 1.0")
    start = struct.unpack("<H", raw[8:10])[0] + 10
    header = ast.literal_eval(raw[10:start].decode("ascii"))
    nr, nc = info["dimensions"]
    if tuple(header["shape"]) != (nr, nc) or header["fortran_order"] or len(raw) - start != nr * nc * 4:
        raise ValueError(f"Форма матрицы изменилась, {file}")
    data = array({"<f4": "f", "<i4": "i"}[header["descr"]])
    data.frombytes(raw[start:])
    if sys.byteorder == "big":
        data.byteswap()
    return tuple(data[k:k + nc] for k in range(0, len(data), nc))


@lru_cache(maxsize=12)
def corpus(name="onegin", model="bgem3"):
    entry = inventory()[name]
    for file, sha in entry["input_files"].items():
        checked(DATA / file, sha)
    docs, sample, _ = load(name)
    if entry["documents"] != list(docs) or entry["questions"] != list(sample):
        raise ValueError("Строки корпуса или вопросов переставлены")
    documents = matrix(name, f"{name}-{model}.npy")
    questions = matrix(name, f"{name}-{model}-q.npy")
    if (len(documents) != len(docs) or len(questions) != len(sample)
            or len(documents[0]) != len(questions[0])):
        raise ValueError("Матрицы не соответствуют корпусу")
    return dict(zip(docs, documents)), dict(zip(sample, questions))


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("Разные размерности")
    return sum(map(mul, a, b))


def unit(row):
    length = math.sqrt(sum(x*x for x in row))
    if length == 0 or not math.isfinite(length):
        raise ValueError("Косинус не определён")
    return [x / length for x in row]


def rank(scores):
    """Исходный порядок при равенстве оценок. Вход — словарь id → оценка."""
    return sorted(scores, key=scores.get, reverse=True)


@lru_cache(maxsize=16)
def dense_scores(name="onegin", model="bgem3"):
    d, q = corpus(name, model)
    return {i: {k: dot(v, text) for k, text in d.items()} for i, v in q.items()}


def dense(name="onegin", model="bgem3", k=10):
    return {q: rank(row)[:k] for q, row in dense_scores(name, model).items()}


def measures(ranks, sample):
    """P@5, R@10, MRR@10, nDCG@10. Порядок метрик из лекции 6."""
    if set(ranks) != set(sample) or not sample:
        raise ValueError("Состав выборки изменился")
    values = []
    for i, (_, grades) in sample.items():
        first, _, rr, _, gain = metrics(ranks[i], grades)
        recall = metrics(ranks[i], grades, 10)[1]
        values.append((first, recall, rr, gain))
    return tuple(round(sum(col) / len(values), 3) for col in zip(*values))


def fragment_rank(model, partition="windows", aggregate=max, cover=True):
    owner = matrix("onegin", partition + "-owner.npy")
    scores = matrix("onegin", f"{partition}-{model}.npy")
    doc_ids = inventory()["onegin"]["documents"]
    questions = inventory()["onegin"]["questions"]
    # Дополнительные 12 окон стоят после 2275 фрагментов исходного опыта.
    if partition == "windows" and not cover:
        owner = owner[:2275]
    out = {}
    for q, row in zip(questions, scores):
        by_id = {d: [] for d in doc_ids}
        for ix, value in zip(owner, row):
            by_id[doc_ids[ix[0]]].append(value)
        out[q] = rank({d: aggregate(v) for d, v in by_id.items()})[:10]
    return out

"""Сравнение двух способов выполнить одно и то же пересечение списков в главе 6."""
from argparse import ArgumentParser
from statistics import median
from time import perf_counter
from retrieval import load, Index, analyse


def measure(action, n=7):
    action()
    elapsed = []
    for _ in range(n):
        start = perf_counter()
        action()
        elapsed.append((perf_counter() - start) * 1000)
    return median(elapsed)


def timing(repeat):
    docs = load("onegin")[0]
    corpus = {f"{j}-{i}": {"текст": d["текст"]} for j in range(repeat) for i, d in docs.items()}
    start = perf_counter()
    idx = Index(corpus, {"текст": 1})
    print(f"{idx.n} записей, построение индекса {perf_counter() - start:.2f} с")
    print("Медианы 7 запусков в мс, после одного пробного запуска")
    print("Запрос | число совпадений И | перебор | списки | отдельно BM25")
    for text in ["дядя правил", "Татьяна письмо", "Москва", "Татьяна"]:
        def scan():
            words = set(analyse(text))
            return [d for d, counts in idx.freq.items() if all(w in counts for w in words)]

        def lookup():
            return idx.intersection(text)

        def rank():
            return idx.search(text, "bm25", 5)

        assert lookup() == scan()
        print(text, len(lookup()), *(f"{measure(f):.3f}" for f in [scan, lookup, rank]), sep=" | ")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=100)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Требуется хотя бы один экземпляр корпуса")
    timing(args.repeat)

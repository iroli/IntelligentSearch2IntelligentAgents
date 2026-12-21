"""Сравнение HNSW, перебора, IVF и сжатия PQ. Входные матрицы должны быть ненулевыми."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np

from retrieval import DATA


def read(path):
    x = np.require(np.load(path, allow_pickle=False), dtype="float32", requirements=["C", "W"])
    if x.ndim != 2 or not np.isfinite(x).all() or (np.linalg.norm(x, axis=1) == 0).any():
        raise ValueError("Проверьте размеры, конечность значений и нормы векторов")
    if not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-6):
        faiss.normalize_L2(x)
    return x


def score(neighbors, truth):
    if neighbors.shape != truth.shape or (truth < 0).any():
        raise ValueError("Эталон должен содержать k ответов на каждый запрос")
    k = truth.shape[1]
    return np.mean([len(set(a).intersection(b)) / k for a, b in zip(neighbors, truth)])


def exact(base, queries):
    index = faiss.IndexFlatIP(base.shape[1])
    index.add(base)
    return index.search(queries, 10)[1]


def measure(idx, queries, truth, repetitions=3):
    elapsed = []
    for _ in range(repetitions):
        start = perf_counter()
        _, neighbors = idx.search(queries, 10)
        elapsed.append(perf_counter() - start)
    return score(neighbors, truth), min(elapsed) * 1000 / len(queries)


def hnsw(x, limit=100):
    sample = np.ascontiguousarray(x[:limit])
    if len(sample) < 10:
        raise ValueError("Нужно не менее десяти документов")
    truth = exact(sample, sample)
    h = faiss.IndexHNSWFlat(x.shape[1], 4, faiss.METRIC_INNER_PRODUCT)
    h.hnsw.efConstruction = 16
    h.add(sample)
    print("Матрица", sample.shape, "с включением самой точки")
    print("efSearch   полнота@10       мс")
    for ef in [1, 2, 4, 8, 16, 32, 64, 128]:
        h.hnsw.efSearch = ef
        recall, ms = measure(h, sample, truth, 20)
        print(f"{ef:8d}   {recall:10.5f}   {ms:.5f}")
    if len(sample) >= 20:
        # Отличие от исходной задачи. Последняя пятая часть не включена в индекс.
        cut = len(sample) - len(sample) // 5
        base, queries = sample[:cut], sample[cut:]
        h = faiss.IndexHNSWFlat(x.shape[1], 4, faiss.METRIC_INNER_PRODUCT)
        h.hnsw.efConstruction = 16
        h.hnsw.efSearch = 16
        h.add(base)
        print("Без общих строк, efSearch=16", round(measure(h, queries, exact(base, queries))[0], 4))


def tuning(x, original_queries=None):
    print("Все документы. M, efSearch, R@10 на строках, на вопросах при наличии")
    tasks = [x] if original_queries is None else [x, original_queries]
    expected = [exact(x, q) for q in tasks]
    for m in [4, 8, 16]:
        h = faiss.IndexHNSWFlat(x.shape[1], m, faiss.METRIC_INNER_PRODUCT)
        h.hnsw.efConstruction = 16
        h.add(x)
        for ef in [32, 64, 128, 256, 512]:
            h.hnsw.efSearch = ef
            print(m, ef, *(round(measure(h, q, t)[0], 5) for q, t in zip(tasks, expected)))


def perturbed(x):
    # Тот же протокол, что и в lecture_12/scripts/hp_extras.py.
    rng = np.random.default_rng(0)
    d = x.shape[1]
    q = x[rng.choice(len(x), 100, replace=False)] + rng.normal(0, .02, (100, d)).astype("float32")
    faiss.normalize_L2(q)
    gt = exact(x, q)
    print("100 возмущённых запросов по всем фрагментам. R@10 и среднее время в мс")
    flat = faiss.IndexFlatIP(d)
    flat.add(x)
    print("Flat", *measure(flat, q, gt))
    h = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
    h.add(x)
    for ef in (16, 64):
        h.hnsw.efSearch = ef
        print("HNSW", ef, *measure(h, q, gt))
    ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, 64, faiss.METRIC_INNER_PRODUCT)
    ivf.train(x)
    ivf.add(x)
    for probes in (1, 8):
        ivf.nprobe = probes
        print("IVF", probes, *measure(ivf, q, gt))


def bench(x, nq, nlist):
    perm = np.random.default_rng(0).permutation(len(x))
    xb, xq = x[perm[nq:]], x[perm[:nq]]
    d = xb.shape[1]
    truth = exact(xb, xq)
    metric = faiss.METRIC_INNER_PRODUCT

    def report(name, index):
        recall, ms = measure(index, xq, truth)
        mb = len(faiss.serialize_index(index)) / 2**20
        print(f"{name:20}  {recall:.5f}  {ms:.5f}  {mb:.2f}")

    print(f"База {len(xb)}, запросов {len(xq)}, размерность {d}, nlist={nlist}")
    print("Метод                  R@10      мс       МиБ")
    flat = faiss.IndexFlatIP(d)
    flat.add(xb)
    report("Flat", flat)
    coarse = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, nlist, metric)
    coarse.train(xb)
    coarse.add(xb)
    for probes in sorted({1, 8, 16, nlist}):
        coarse.nprobe = probes
        report(f"IVF {probes}", coarse)
    if nlist == 128 and d == 384:
        pq = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, 128, 48, 8, metric)
        pq.train(xb)
        pq.nprobe = 16
        refine = faiss.IndexRefineFlat(pq)
        refine.add(xb)
        report("IVF+PQ 16", pq)
        refine.k_factor = 10
        report("уточнение 100", refine)
    for m in [8, 16, 32]:
        h = faiss.IndexHNSWFlat(d, m, metric)
        h.hnsw.efConstruction = 40
        h.add(xb)
        if m == 16:
            levels = faiss.vector_to_array(h.hnsw.levels)
            print("Слои", [int((levels > j).sum()) for j in range(levels.max())])
        for ef in ([64] if m == 8 else [16] if m == 16 else [16, 32, 128]):
            h.hnsw.efSearch = ef
            report(f"HNSW M={m}, ef={ef}", h)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--vectors", type=Path, default=DATA / "vectors/onegin-bgem3.npy")
    p.add_argument("--course", type=Path, help="распакованный архив материалов курса")
    opt = p.parse_args()
    faiss.omp_set_num_threads(1)
    print("Faiss", faiss.__version__, "потоков", faiss.omp_get_max_threads())
    matrix = read(opt.vectors)
    hnsw(matrix)
    if len(matrix) >= 10:
        if len(matrix) > 100:
            hnsw(matrix, len(matrix))
        query_path = opt.vectors.with_name(opt.vectors.stem + "-q.npy")
        tuning(matrix, read(query_path) if query_path.exists() else None)
    if opt.course:
        bench(read(opt.course / "lecture_6/data/emb_headlines.npy"), 1000, 128)
        hp = read(opt.course / "lecture_12/data/emb_bge_m3.npy")
        perturbed(hp)
        bench(hp, 500, 64)


if __name__ == "__main__":
    main()

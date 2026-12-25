"""
Serving cost of one query vector (mean__zcaU) against max-sim over the user's book vectors
(maxsim__raw), exact and with a faiss HNSW index, on the first 2000 TEST users.

  exact_single  one items @ query product, top-100
  exact_maxsim  max over the user's (up to 10) book vectors, top-100
  hnsw          IndexHNSWFlat (M=32, efConstruction=200, inner product): top-100 search of
                the single vector, or of every book vector merged by maximum score;
                recall@100 against the exact list of the same method

faiss searches with max(efSearch, k) candidates, so efSearch=64 behaves as 100 for top-100.
Each (stage, thread setting) is its own process, so peak RSS (VmHWM) belongs to the method.
Times are the median of 3 passes over the users, after a warm-up, excluding the query
transform. Output: results/granularity/latency_{domain}.json.

Usage:
    python -m experiments.granularity.latency --domain music
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

N_USERS, REPEATS, WARMUP, K = 2_000, 3, 100, 100
EF_SEARCH = (64, 256)
STAGES = ("exact_single", "exact_maxsim", "hnsw")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def top(scores: np.ndarray, k: int = K) -> np.ndarray:
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")]


def merge_max(scores: np.ndarray, ids: np.ndarray, k: int = K) -> np.ndarray:
    """Top-``k`` distinct ids of several result lists, each id at its maximum score."""
    scores, ids = scores.ravel(), ids.ravel()
    ids = ids[np.argsort(-scores, kind="stable")]
    ids = ids[ids >= 0]
    _, first = np.unique(ids, return_index=True)
    return ids[np.sort(first)][:k]


def recall(approx: list[np.ndarray], exact: np.ndarray) -> float:
    return float(np.mean([len(np.intersect1d(a, e)) / len(e) for a, e in zip(approx, exact)]))


def vm_mb(key: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(key):
            return round(int(line.split()[1]) / 1024)
    raise KeyError(key)


def timed(fn, n: int) -> tuple[float, list]:
    """(median ms per user over REPEATS passes of ``fn(i)``, results of the last pass)."""
    for i in range(min(WARMUP, n)):
        fn(i)
    passes = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        out = [fn(i) for i in range(n)]
        passes.append((time.perf_counter() - t0) * 1000 / n)
    return float(np.median(passes)), out


def prepare(domain: str, work: Path) -> None:
    from acw.corrections import l2_normalize, zca_power
    from experiments.granularity import common as C
    from experiments.granularity.run_corrections import REGISTRY, _load_matrix, window_books

    src = REGISTRY[(domain, "gte", "titlecat")]
    pop = C.build_population(domain, src)
    emb = C.load_embeddings(src, pop, ("train_users",), shrinkage=False)
    books, book_idx = _load_matrix(src.books, src.books_idx)
    users = pop.eval_users["test"][:N_USERS]
    vecs = [
        l2_normalize(books[[book_idx[a] for a in window_books(pop.history[u], book_idx)]])
        for u in users
    ]
    q = zca_power(emb.eval_prof["test"][:N_USERS], *emb.moments["train_users"], 1.0)
    np.save(work / "items.npy", np.ascontiguousarray(l2_normalize(emb.items), np.float32))
    np.save(work / "single.npy", np.ascontiguousarray(q, np.float32))
    np.save(work / "books.npy", np.vstack(vecs).astype(np.float32))
    np.save(work / "ends.npy", np.cumsum([len(v) for v in vecs]))


def worker(stage: str, threads: int, work: Path) -> None:
    from threadpoolctl import threadpool_limits

    items = np.load(work / "items.npy")
    single = np.load(work / "single.npy")
    books = np.split(np.load(work / "books.npy"), np.load(work / "ends.npy")[:-1])
    n, out = len(single), {"n_users": len(single), "n_items": len(items)}
    if threads:
        threadpool_limits(threads)
    if stage == "exact_single":
        out["ms_per_user"], lists = timed(lambda i: top(items @ single[i]), n)
        np.save(work / "exact_single.npy", np.stack(lists))
    elif stage == "exact_maxsim":
        out["ms_per_user"], lists = timed(lambda i: top((books[i] @ items.T).max(0)), n)
        np.save(work / "exact_maxsim.npy", np.stack(lists))
    else:
        import faiss

        if threads:
            faiss.omp_set_num_threads(threads)
        out["faiss_threads"] = faiss.omp_get_max_threads()
        before = vm_mb("VmRSS")
        t0 = time.perf_counter()
        index = faiss.IndexHNSWFlat(items.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
        index.add(items)
        out["build_s"] = round(time.perf_counter() - t0, 1)
        out["index_rss_mb"] = vm_mb("VmRSS") - before
        del items
        for ef in EF_SEARCH:
            index.hnsw.efSearch = ef
            for name, fn in (
                ("single", lambda i: index.search(single[i : i + 1], K)[1][0]),
                ("maxsim", lambda i: merge_max(*index.search(books[i], K))),
            ):
                ms, lists = timed(fn, n)
                exact = np.load(work / f"exact_{name}.npy")
                out[f"{name}_ef{ef}"] = {"ms_per_user": ms, "recall@100": recall(lists, exact)}
    out["peak_rss_mb"] = vm_mb("VmHWM")
    if stage == "hnsw":
        out["index_serialized_mb"] = round(faiss.serialize_index(index).nbytes / 2**20)
    (work / f"{stage}_{threads}.json").write_text(json.dumps(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--domain", choices=("music", "movies", "games"), required=True)
    ap.add_argument("--stage", choices=("prepare", *STAGES), help="internal (subprocess)")
    ap.add_argument("--threads", type=int, default=0, help="internal; 0 = library default")
    ap.add_argument("--work", type=Path, help="internal / directory of the intermediate arrays")
    args = ap.parse_args()
    if args.stage == "prepare":
        return prepare(args.domain, args.work)
    if args.stage:
        return worker(args.stage, args.threads, args.work)

    work = args.work or Path(tempfile.mkdtemp(prefix=f"latency_{args.domain}_"))
    work.mkdir(parents=True, exist_ok=True)

    def spawn(stage: str, threads: int) -> None:
        env = dict(os.environ)
        if threads:
            env.update(dict.fromkeys(THREAD_VARS, str(threads)))
        cmd = [sys.executable, "-m", "experiments.granularity.latency", "--domain", args.domain]
        cmd += ["--stage", stage, "--threads", str(threads), "--work", str(work)]
        subprocess.run(cmd, env=env, check=True)

    spawn("prepare", 0)
    out = {"domain": args.domain, "cpu_count": os.cpu_count(), "k": K, "repeats": REPEATS}
    for label, threads in (("1_thread", 1), ("default_threads", 0)):
        out[label] = {}
        for stage in STAGES:
            spawn(stage, threads)
            out[label][stage] = json.loads((work / f"{stage}_{threads}.json").read_text())
            print(label, stage, out[label][stage], flush=True)
    from acw.settings import GRANULARITY_DIR

    (GRANULARITY_DIR / f"latency_{args.domain}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

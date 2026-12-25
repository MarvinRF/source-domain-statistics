"""
User profiles beyond mean pooling, with and without corrections. Same book window as H2,
same users, same catalog.

Profiles (from the book vectors of the window, time-ascending):
  mean            H2: l2 of the mean
  recency_h{1,3,10}  weighted mean, weight 0.5 ** ((n-1-j)/h) for book j of n; h selected on
                  VAL (exact nDCG@10 of the uncorrected arm), the same h for every correction
  maxsim          score(i) = max over the books of s(b_j, i)
  kcent           score(i) = max over min(3, n) KMeans centroids of the book vectors
  lme_t{tau}      score(i) = tau * log mean_j exp(s(b_j, i) / tau) (tau -> 0: maxsim,
                  tau -> inf: mean of the per-book scores)
  topm{m}         mean of the min(m, n) largest s(b_j, i)
tau and m are selected on VAL (exact nDCG@10 of the uncorrected arm). All tau / m are run
uncorrected; the corrections are run for the selected ones only.

Corrections (source statistics = moments of the source catalog):
  raw      none
  centerB  subtract the source mean from the books, queries only
  zcaB     ZCA of the source catalog on the books, queries only
  zcaC     query raw, items whitened with the target-catalog moments
  zcaU     (mean only) ZCA of the train profiles on the H2 profile: the paper's reference
For centerB / zcaB the pooled profiles apply the affine map to the unnormalised (weighted)
mean, which equals pooling the mapped books, and normalise after pooling; maxsim and kcent
map and normalise each book vector before matching or clustering. (query_norm's
zca_books_catalog_a1.0 maps the already normalised H2 profile, so it is not mean__zcaB.)

``mean__raw`` and ``mean__zcaU`` must reproduce the committed query_norm_{domain}_gte.json.

Outputs (results/granularity/): profiles_alt_{domain}_gte.{csv.gz,json}, _val.csv.gz;
--stats writes {stats,tally,summary}_profiles_alt.csv and a provenance JSON.

Usage:
    python -m experiments.granularity.profiles_alt --domain music
    python -m experiments.granularity.profiles_alt --stats
"""

from __future__ import annotations

import argparse
import logging
import time
import warnings
from functools import partial

import numpy as np
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from acw.corrections import center, l2_normalize, zca_power
from acw.evaluation.pipeline import MAX_K
from acw.evaluation.ranking import top_k, top_k_scores
from experiments.granularity import common as C
from experiments.granularity.hubness import (
    ENCODER,
    ZU,
    hubness_of,
    paired_stats,
    reference_check,
)
from experiments.granularity.run_corrections import REGISTRY, _load_matrix, window_books

log = logging.getLogger("profiles_alt")

H = (1, 3, 10)
N_CENTROIDS = 3
TAUS = (0.01, 0.02, 0.05, 0.1, 0.2)
TOPM = (2, 3, 5)
USER_BATCH = 128
SEED = 42


def recency_mean(vecs: np.ndarray, h: float) -> np.ndarray:
    """Weighted mean (not normalised) of time-ascending vectors with half-life ``h``."""
    w = 0.5 ** (np.arange(len(vecs) - 1, -1, -1) / h)
    return (w / w.sum()).astype(np.float32) @ vecs


def centroids(vecs: np.ndarray) -> np.ndarray:
    """L2-normalised KMeans centroids of the (normalised) book vectors of one user."""
    if len(vecs) == 1:
        return vecs
    km = KMeans(min(N_CENTROIDS, len(vecs)), n_init=10, random_state=SEED).fit(vecs)
    return l2_normalize(km.cluster_centers_)


def pool_max(S: np.ndarray) -> np.ndarray:
    return S.max(0)


def pool_lme(S: np.ndarray, tau: float) -> np.ndarray:
    """``tau * log(mean(exp(S / tau)))`` over the vectors (rows of ``S``), shifted by the max."""
    top = S.max(0)
    return top + tau * np.log(np.exp((S - top) / tau).mean(0))


def pool_topm(S: np.ndarray, m: int) -> np.ndarray:
    """Mean of the ``min(m, n)`` largest of the ``n`` rows of ``S``, per column."""
    n = len(S)
    if m >= n:
        return S.mean(0)
    return np.partition(S, n - m, axis=0)[n - m :].mean(0)


def pool_rank(sets: list[np.ndarray], items: np.ndarray, k: int, pools: dict) -> dict:
    """pool name -> top-``k`` items per user; ``pools[name]`` reduces the (vectors x items)
    similarities of one user to one score per item."""
    out: dict = {name: [] for name in pools}
    for i in range(0, len(sets), USER_BATCH):
        batch = sets[i : i + USER_BATCH]
        S = np.vstack(batch) @ items.T
        parts = np.split(S, np.cumsum([len(v) for v in batch])[:-1])
        for name, fn in pools.items():
            out[name].append(top_k_scores(np.stack([fn(p) for p in parts]), k))
    return {name: np.vstack(v) for name, v in out.items()}


def max_rank(sets: list[np.ndarray], items: np.ndarray, k: int) -> np.ndarray:
    """Top-``k`` items per user by the maximum inner product over the user's vectors."""
    return pool_rank(sets, items, k, {"max": pool_max})["max"]


def run(domain: str, encoder: str = ENCODER) -> None:
    t0 = time.time()
    src = REGISTRY[(domain, encoder, "titlecat")]
    pop = C.build_population(domain, src)
    emb = C.load_embeddings(src, pop, shrinkage=False)
    items = emb.items
    books, book_idx = _load_matrix(src.books, src.books_idx)
    mom_b, mom_c, mom_u = (
        emb.moments[s] for s in ("books_catalog", "target_catalog", "train_users")
    )
    windows = {
        s: [[book_idx[a] for a in window_books(pop.history[u], book_idx)] for u in users]
        for s, users in pop.eval_users.items()
    }
    used = np.unique([r for w in windows.values() for rows in w for r in rows])
    pos = {r: i for i, r in enumerate(used)}
    raw_books = books[used]
    # correction of single vectors (normalised output) and of an unnormalised pooled vector
    maps = {
        "raw": (lambda x: x, l2_normalize),
        "centerB": (lambda x: center(x, mom_b.mean), lambda x: center(x, mom_b.mean)),
        "zcaB": (lambda x: zca_power(x, *mom_b, 1.0), lambda x: zca_power(x, *mom_b, 1.0)),
    }
    del books
    items_c = zca_power(items, *mom_c, 1.0)
    lme = {f"lme_t{t}": partial(pool_lme, tau=t) for t in TAUS}
    topm = {f"topm{m}": partial(pool_topm, m=m) for m in TOPM}

    rankings: dict[str, dict[str, np.ndarray]] = {s: {} for s in pop.eval_users}
    local = {s: [[pos[r] for r in rows] for rows in wins] for s, wins in windows.items()}

    def rank_sets(s: str, c: str, pools: dict) -> None:
        """maxsim, the ``pools`` and kcent of split ``s`` under correction ``c`` (and, with
        the raw books, the item-side correction zcaC)."""
        vecs = maps[c][0](raw_books)
        sets = [vecs[r] for r in local[s]]
        with threadpool_limits(1), warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # repeated books
            cents = [centroids(v) for v in sets]
        for target, tag in ((items, c), *(((items_c, "zcaC"),) if c == "raw" else ())):
            R = rankings[s]
            for name, r in pool_rank(sets, target, MAX_K, {"maxsim": pool_max, **pools}).items():
                R[f"{name}__{tag}"] = r
            R[f"kcent__{tag}"] = max_rank(cents, target, MAX_K)
        log.info(f"ranked set profiles of {s}, {c}")

    for s in windows:
        rank_sets(s, "raw", {**lme, **topm})
    val_raw = C.score(pop, "val", rankings["val"])
    best = {
        f"{tag}_sel": C.select_best(val_raw, [f"{n}__raw" for n in pools]).split("__")[0]
        for tag, pools in (("lme", lme), ("topm", topm))
    }
    chosen = {n: {**lme, **topm}[n] for n in best.values()}

    for s in windows:
        R = rankings[s]
        pooled = {
            f"recency_h{h}": np.stack([recency_mean(raw_books[r], h) for r in local[s]]) for h in H
        }
        pooled["mean"] = np.stack([raw_books[r].mean(0) for r in local[s]])
        h2 = emb.eval_prof[s]  # mean__raw, mean__zcaC and mean__zcaU use H2 itself
        for name, prof in pooled.items():
            q = h2 if name == "mean" else l2_normalize(prof)
            R[f"{name}__raw"] = top_k(q, items, MAX_K)
            R[f"{name}__zcaC"] = top_k(q, items_c, MAX_K)
            for c in ("centerB", "zcaB"):
                R[f"{name}__{c}"] = top_k(maps[c][1](prof), items, MAX_K)
        R["mean__zcaU"] = top_k(zca_power(h2, *mom_u, 1.0), items, MAX_K)
        log.info(f"ranked pooled profiles of {s}")
        for c in ("centerB", "zcaB"):
            rank_sets(s, c, chosen)

    val = C.score(pop, "val", rankings["val"])
    test = C.score(pop, "test", rankings["test"], d2=True, strata=True)
    means = C.block_means(test)
    check = reference_check(means, domain, {"mean__raw": "raw", "mean__zcaU": ZU}, encoder)
    sel = C.select_best(val, [f"recency_h{h}__raw" for h in H]).split("__")[0]
    log.info(f"selected on VAL: {sel}, {best}")

    stem = f"profiles_alt_{domain}_{encoder}"
    summary = {
        "domain": domain,
        "encoder": encoder,
        "model": src.model,
        "text": "titlecat",
        "n_eval_users": {s: len(u) for s, u in pop.eval_users.items()},
        "selection": "VAL users, mean exact nDCG@10 of the __raw arms, ties to the first value",
        "selected": {"recency": sel, **best},
        "hubness_test": {n: hubness_of(r, len(items)) for n, r in rankings["test"].items()},
        "val": C.block_means(val),
        "test": means,
        "reference_check_max_abs_diff": check,
        "provenance": C.provenance_of(pop, *emb.files),
        **C.run_info(t0),
    }
    C.write_run(stem, test, summary)
    val.to_csv(C.OUT_DIR / f"{stem}_val.csv.gz", index=False, float_format="%.6g")


def families(summ: dict) -> dict[str, list[tuple[str, str, str]]]:
    profiles = {"recency_sel": summ["selected"]["recency"], "maxsim": "maxsim", "kcent": "kcent"}
    out = {}
    for tag, p in profiles.items():
        out[f"{tag}_vs_raw"] = [
            (f"{tag}:{c}_vs_raw", f"{p}__{c}", f"{p}__raw") for c in ("zcaB", "centerB")
        ]
        out[f"{tag}_side"] = [(f"{tag}:zcaB_vs_zcaC", f"{p}__zcaB", f"{p}__zcaC")]
    out["profile_vs_mean"] = [
        (f"{tag}_vs_mean:{c}", f"{p}__{c}", f"mean__{c}")
        for tag, p in profiles.items()
        for c in ("raw", "zcaB")
    ]
    sel = summ["selected"]
    pooled = {t: sel[f"{t}_sel"] for t in ("lme", "topm")}
    out["vs_reference"] = [
        (f"{tag}_vs_zcaU", f"{p}__raw", "mean__zcaU")
        for tag, p in {
            "maxsim": "maxsim",
            "kcent": "kcent",
            **{f"{t}_sel": p for t, p in pooled.items()},
        }.items()
    ] + [("maxsim_vs_popularity", "maxsim__raw", "popularity")]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--domain", choices=C.DOMAINS + C.DOMAINS2)
    ap.add_argument("--stats", action="store_true", help="paired tests over the finished runs")
    ap.add_argument("--encoder", default=ENCODER)
    ap.add_argument("--pairset", choices=("music_encoders",), default="", help="with --stats")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    if args.stats:
        paired_stats("profiles_alt", families, args.pairset)
    elif args.domain:
        run(args.domain, args.encoder)
    else:
        ap.error("give --domain or --stats")


if __name__ == "__main__":
    main()

"""
Training-free retrieval-side hubness reduction, compared with query normalisation.

The query bank B is the H2 profiles of the TRAIN users. s(q, i) = q . x_i on L2-normalised
vectors, raw target catalog. Two query families: ``raw`` (query q, bank B) and ``zU``
(query and bank transformed with ZCA of the train profiles; ``zca_power`` already returns
L2-normalised rows, so both families are cosines without any further step).

  {f}_csls_k{CSLS_K}       2 s(q,i) - r_B(i), r_B = mean of the k largest s(b,i)   (Conneau 2018)
  {f}_mp                   log Phi((s-mu_q)/sd_q) + log Phi((s-mu_i)/sd_i)         (Schnitzer 2012)
                           mu_q, sd_q over the catalog; mu_i, sd_i over B
  {f}_qbnorm_b{BETAS}          b s(q,i) - logsumexp_{b' in B} b s(b',i)             (Bogolin 2022)

Reference arms: ``raw`` and ``zca_train_users_a1.0`` (must reproduce the committed
query_norm_{domain}_gte.json). VAL users (exact nDCG@10) select k and beta per family.

Outputs (results/granularity/): hubness_{domain}_gte.{csv.gz,json}, _val.csv.gz;
--stats writes {stats,tally,summary}_hubness.csv and a provenance JSON.

Usage:
    python -m experiments.granularity.hubness --domain music
    python -m experiments.granularity.hubness --stats
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.special import log_ndtr
from scipy.stats import skew

from acw.corrections import zca_power
from acw.evaluation.pipeline import MAX_K
from acw.evaluation.ranking import top_k, top_k_scores
from acw.provenance import provenance
from experiments.granularity import common as C
from experiments.granularity.run_corrections import REGISTRY

log = logging.getLogger("hubness")

ENCODER = "gte"
FAMILIES = ("raw", "zU")
CSLS_K = (5, 10, 50, 100, 200, 500, 1000)
BETAS = (1, 5, 10, 20, 50, 100, 200, 500)
ITEM_CHUNK = 2_000  # items per item x bank block (at most ~0.4 GB per block)
QUERY_BATCH = 256
ZU = "zca_train_users_a1.0"


def item_stats(items: np.ndarray, bank: np.ndarray, chunk: int = ITEM_CHUNK) -> dict:
    """Per-item statistics of the similarities with the bank: r[k] (CSLS), mu and sd (MP),
    lse[beta] (inverted softmax)."""
    n = len(items)
    ks = {k: min(k, len(bank)) for k in CSLS_K}
    top = max(ks.values())
    r = {k: np.empty(n, np.float32) for k in CSLS_K}
    mu, sd = np.empty(n, np.float32), np.empty(n, np.float32)
    lse = {b: np.empty(n, np.float32) for b in BETAS}
    for i in range(0, n, chunk):
        S = items[i : i + chunk] @ bank.T
        sl = slice(i, i + len(S))
        best = -np.sort(-np.partition(S, S.shape[1] - top, axis=1)[:, -top:], axis=1)
        for k, kk in ks.items():
            r[k][sl] = best[:, :kk].mean(1)
        mean = S.mean(1, dtype=np.float64)
        mu[sl] = mean
        m = best[:, :1]
        sd[sl] = S.std(1, dtype=np.float64, mean=mean[:, None])
        S -= m
        for b in BETAS:
            lse[b][sl] = b * m[:, 0] + np.log(np.exp(b * S).sum(1, dtype=np.float64))
    return {"r": r, "mu": mu, "sd": sd, "lse": lse}


def csls(S: np.ndarray, r: np.ndarray) -> np.ndarray:
    return 2.0 * S - r


def mutual_proximity(S: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    mq, sq = S.mean(1, keepdims=True), S.std(1, keepdims=True)
    out = log_ndtr((S - mq) / np.maximum(sq, 1e-12))
    out += log_ndtr((S - mu) / np.maximum(sd, 1e-12))
    return out


def qbnorm(S: np.ndarray, beta: float, lse: np.ndarray) -> np.ndarray:
    return beta * S - lse


def rescorers(st: dict) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Method name -> score matrix of the method from the similarity matrix."""
    return {
        **{f"csls_k{k}": lambda S, k=k: csls(S, st["r"][k]) for k in CSLS_K},
        "mp": lambda S: mutual_proximity(S, st["mu"], st["sd"]),
        **{f"qbnorm_b{b}": lambda S, b=b: qbnorm(S, b, st["lse"][b]) for b in BETAS},
    }


def reference_check(
    means: dict, domain: str, equiv: dict[str, str], encoder: str = ENCODER
) -> float:
    """Largest difference of the TEST means of ``equiv`` (new name -> query_norm name) to the
    committed query_norm summary, over every ground-truth level."""
    ref = json.loads((C.OUT_DIR / f"query_norm_{domain}_{encoder}.json").read_text())["test"]
    worst = 0.0
    for gt in ref:
        for new, old in equiv.items():
            for key in ("nDCG@10", "R@100", "n", "n_hit10"):
                worst = max(worst, abs(means[gt][new][key] - ref[gt][old][key]))
    assert worst <= 1e-9, f"{domain}: reference check failed, max abs diff {worst}"
    log.info(f"reference check: max abs diff {worst}")
    return worst


def hubness_of(ranking: np.ndarray, n_items: int) -> dict:
    counts = np.bincount(ranking[:, :10].ravel(), minlength=n_items)
    return {"skew_n10": float(skew(counts)), "never_top10_share": float((counts == 0).mean())}


def run(domain: str, encoder: str = ENCODER) -> None:
    t0 = time.time()
    src = REGISTRY[(domain, encoder, "titlecat")]
    pop = C.build_population(domain, src)
    emb = C.load_embeddings(src, pop, shrinkage=False)
    items, mom_u = emb.items, emb.moments["train_users"]

    transforms = {"raw": lambda q: q, "zU": lambda q: zca_power(q, *mom_u, 1.0)}
    rankings: dict[str, dict[str, np.ndarray]] = {s: {} for s in pop.eval_users}
    for f in FAMILIES:
        fn = transforms[f]
        methods = rescorers(item_stats(items, fn(emb.train_prof)))
        log.info(f"{f}: item statistics over {len(emb.train_prof)} bank profiles")
        for s, prof in emb.eval_prof.items():
            q = fn(prof)
            rankings[s]["raw" if f == "raw" else ZU] = top_k(q, items, MAX_K)
            out = {m: [] for m in methods}
            for i in range(0, len(q), QUERY_BATCH):
                S = q[i : i + QUERY_BATCH] @ items.T
                for m, score in methods.items():
                    out[m].append(top_k_scores(score(S), MAX_K))
            for m, blocks in out.items():
                rankings[s][f"{f}_{m}"] = np.vstack(blocks)
            log.info(f"{f}: ranked {s}")

    val = C.score(pop, "val", rankings["val"])
    test = C.score(pop, "test", rankings["test"], d2=True, strata=True)
    means = C.block_means(test)
    check = reference_check(means, domain, {"raw": "raw", ZU: ZU}, encoder)
    selected = {
        f: {
            "csls": C.select_best(val, [f"{f}_csls_k{k}" for k in CSLS_K]),
            "qbnorm": C.select_best(val, [f"{f}_qbnorm_b{b}" for b in BETAS]),
        }
        for f in FAMILIES
    }
    log.info(f"selected on VAL: {selected}")

    stem = f"hubness_{domain}_{encoder}"
    summary = {
        "domain": domain,
        "encoder": encoder,
        "model": src.model,
        "text": "titlecat",
        "n_eval_users": {s: len(u) for s, u in pop.eval_users.items()},
        "n_bank_profiles": len(emb.train_prof),
        "selection": "VAL users, mean exact nDCG@10, ties to the first arm of the listed order",
        "selected": selected,
        "hubness_test": {n: hubness_of(r, len(items)) for n, r in rankings["test"].items()},
        "val": C.block_means(val),
        "test": means,
        "reference_check_max_abs_diff": check,
        "provenance": C.provenance_of(pop, *emb.files),
        **C.run_info(t0),
    }
    C.write_run(stem, test, summary)
    val.to_csv(C.OUT_DIR / f"{stem}_val.csv.gz", index=False, float_format="%.6g")


PAIRSETS = {
    "": [(d, ENCODER) for d in (*C.DOMAINS, *C.DOMAINS2)],
    "music_encoders": [("music", e) for e in ("gte", "bge-large", "minilm", "nomic")],
}


def paired_stats(
    name: str, families: Callable[[dict], dict[str, list[tuple]]], pairset: str = ""
) -> None:
    """Paired tests on the TEST users of the finished runs ``{name}_{domain}_{encoder}`` of
    ``pairset``, levels exact and d2; ``families(summary)`` gives family -> (test id, condition,
    reference), Holm each. Outputs of a named pairset get the suffix ``_{pairset}``."""
    rows, summ_rows, files = [], [], []
    for domain, encoder in PAIRSETS[pairset]:
        stem = f"{name}_{domain}_{encoder}"
        path = C.OUT_DIR / f"{stem}.json"
        if not path.exists():
            log.warning(f"{stem}: no result, skipped")
            continue
        summ = json.loads(path.read_text())
        files.append(C.OUT_DIR / f"{stem}.csv.gz")
        summ_rows += C.flat_rows(summ)
        for gt in ("exact", "d2"):
            for metric, wide in C.wide_test(stem, gt).items():
                meta = {"domain": domain, "encoder": encoder, "gt": gt, "metric": metric}
                for family, pairs in families(summ).items():
                    rows += C.paired_rows(wide, pairs, meta, family)
        log.info(f"{stem}: tested")
    out = f"{name}_{pairset}" if pairset else name
    by = ["domain", *(["encoder"] if pairset else []), "family", "test", "gt", "metric"]
    fmt = {"index": False, "float_format": "%.6g"}
    pd.DataFrame(rows).to_csv(C.OUT_DIR / f"stats_{out}.csv", **fmt)
    C.tally(rows, by).to_csv(C.OUT_DIR / f"tally_{out}.csv", index=False)
    pd.DataFrame(summ_rows).to_csv(C.OUT_DIR / f"summary_{out}.csv", **fmt)
    prov = {"runs": [p.name for p in files], "provenance": provenance(files)}
    (C.OUT_DIR / f"stats_{out}_provenance.json").write_text(json.dumps(prov, indent=2))
    log.info(f"saved stats_{out}.csv ({len(rows)} rows), tally_{out}.csv, summary_{out}.csv")


def families(summ: dict) -> dict[str, list[tuple[str, str, str]]]:
    sel = summ["selected"]
    arm = {
        f: {"csls": sel[f]["csls"], "mp": f"{f}_mp", "qbnorm": sel[f]["qbnorm"]} for f in FAMILIES
    }
    return {
        "vs_raw": [(f"raw_{m}_vs_raw", c, "raw") for m, c in arm["raw"].items()],
        "query_vs_hub": [(f"zU_query_vs_raw_{m}", ZU, c) for m, c in arm["raw"].items()],
        "stacked": [(f"zU_{m}_vs_zU_query", c, ZU) for m, c in arm["zU"].items()],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--domain", choices=C.DOMAINS + C.DOMAINS2)
    ap.add_argument("--stats", action="store_true", help="paired tests over the finished runs")
    ap.add_argument("--encoder", default=ENCODER)
    ap.add_argument("--pairset", choices=("music_encoders",), default="", help="with --stats")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    if args.stats:
        paired_stats("hubness", families, args.pairset)
    elif args.domain:
        run(args.domain, args.encoder)
    else:
        ap.error("give --domain or --stats")


if __name__ == "__main__":
    main()

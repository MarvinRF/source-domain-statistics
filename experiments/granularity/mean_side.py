"""
Side of the correction on the mean profile: paired tests on the per-user files of
``profiles_alt`` (nothing is ranked here).

  a  mean__zcaB    vs mean__zcaC   ZCA of the query with source statistics vs of the items
                                   with target-catalog statistics
  b  mean__centerB vs mean__raw    centring of the query with the source mean vs none
  c  mean__centerB vs mean__zcaB   centring vs ZCA, both on the query with source statistics

Holm within (pair, level, metric), the three contrasts only. Same estimators as
stats_profiles_alt (``common.paired_rows``).

Outputs (results/granularity/): stats_mean_side.csv (TEST), stats_mean_side_val.csv (VAL
replication, exact level only), multisplit_mean_side.csv (TEST exact nDCG@10 on the five
user splits, books pairs) and stats_mean_side_provenance.json.

Usage:
    python -m experiments.granularity.mean_side
"""

from __future__ import annotations

import json

import pandas as pd

from acw.provenance import provenance
from experiments.granularity import common as C

ENCODER = "gte"
SEEDS = (42, 43, 44, 45, 46)
FAMILY = "mean_side"
CONTRASTS = [
    ("a:zcaB_vs_zcaC", "mean__zcaB", "mean__zcaC"),
    ("b:centerB_vs_raw", "mean__centerB", "mean__raw"),
    ("c:centerB_vs_zcaB", "mean__centerB", "mean__zcaB"),
]
ARMS = ("mean__raw", "mean__zcaB", "mean__zcaC", "mean__centerB")


def test_pair(stem: str, domain: str, gt: str) -> tuple[list[dict], dict]:
    """Rows of the two metrics of one per-user file at level ``gt``, and the wide tables."""
    rows, wides = [], C.wide_test(stem, gt)
    for metric, wide in wides.items():
        meta = {"domain": domain, "encoder": ENCODER, "gt": gt, "metric": metric}
        rows += C.paired_rows(wide, CONTRASTS, meta, FAMILY)
    return rows, wides


def main() -> None:
    files = []
    for suffix, levels in (("", ("exact", "d2")), ("_val", ("exact",))):
        rows = []
        for domain in (*C.DOMAINS, *C.DOMAINS2):
            stem = f"profiles_alt_{domain}_{ENCODER}{suffix}"
            files.append(C.OUT_DIR / f"{stem}.csv.gz")
            for gt in levels:
                rows += test_pair(stem, domain, gt)[0]
        pd.DataFrame(rows).to_csv(
            C.OUT_DIR / f"stats_mean_side{suffix}.csv", index=False, float_format="%.6g"
        )
        print(f"\n== tally {suffix or '_test'}")
        print(C.tally(rows, ["test"]).to_string(index=False))
        print(C.tally(rows, ["test", "gt", "metric"]).to_string(index=False))

    out = []
    for domain in C.DOMAINS:
        for seed in SEEDS:
            sub = "" if seed == 42 else f"seed{seed}/"
            stem = f"{sub}profiles_alt_{domain}_{ENCODER}"
            if seed != 42:  # seed 42 is already listed above
                files.append(C.OUT_DIR / f"{stem}.csv.gz")
            rows, wides = test_pair(stem, domain, "exact")
            row = {"domain": domain, "seed": seed}
            row |= {arm: wides["ndcg10"][arm].mean() for arm in ARMS}
            # the per-user file must agree with the means of its run summary
            means = json.loads((C.OUT_DIR / f"{stem}.json").read_text())["test"]["exact"]
            for arm in ARMS:
                assert abs(row[arm] - means[arm]["nDCG@10"]) < 1e-6, (stem, arm)
            for r in rows:
                if r["metric"] == "ndcg10":
                    key = r["test"].split(":")[0]
                    row |= {
                        f"{key}_verdict": C.verdict(r),
                        f"{key}_mean_diff": r["mean_diff"],
                        f"{key}_p_holm": r["p_holm_signflip"],
                    }
            out.append(row)
    ms = pd.DataFrame(out)
    ms.to_csv(C.OUT_DIR / "multisplit_mean_side.csv", index=False, float_format="%.6g")
    print(ms.to_string(index=False))
    for key in "abc":
        print(f"\n{key}\n{ms.groupby(['domain', f'{key}_verdict']).size().unstack(fill_value=0)}")

    prov = {"runs": [str(p.relative_to(C.OUT_DIR)) for p in files], "provenance": provenance(files)}
    (C.OUT_DIR / "stats_mean_side_provenance.json").write_text(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()

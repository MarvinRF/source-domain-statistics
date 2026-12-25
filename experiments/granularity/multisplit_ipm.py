"""
Aggregates the hubness and profiles_alt runs over the 5 user splits (seed 42 = the main
results, 43-46 = results/granularity/seed{S}/): TEST exact nDCG@10 of the headline arms
and the Holm-adjusted paired verdicts of each run's own family.

The best raw hubness arm is chosen on VAL (not on TEST) among CSLS, mutual proximity and
inverted softmax.

Usage (after --stats of both experiments for every seed):
    python -m experiments.granularity.multisplit_ipm
"""

from __future__ import annotations

import json

import pandas as pd

from acw.settings import RESULTS_DIR
from experiments.granularity import common as C

BASE = RESULTS_DIR / "granularity"
SEEDS = (42, 43, 44, 45, 46)
# column -> (experiment, family, test id)
CONTRASTS = {
    **{
        f"zca_vs_{m}": ("hubness", "query_vs_hub", f"zU_query_vs_raw_{m}")
        for m in ("csls", "mp", "qbnorm")
    },
    "maxsim_vs_zcaU": ("profiles_alt", "vs_reference", "maxsim_vs_zcaU"),
    "maxsim_zcaB_vs_zcaC": ("profiles_alt", "maxsim_side", "maxsim:zcaB_vs_zcaC"),
    "kcent_zcaB_vs_zcaC": ("profiles_alt", "kcent_side", "kcent:zcaB_vs_zcaC"),
}


def main() -> None:
    rows = []
    for seed in SEEDS:
        d = BASE if seed == 42 else BASE / f"seed{seed}"
        stats = {n: pd.read_csv(d / f"stats_{n}.csv") for n in ("hubness", "profiles_alt")}
        for domain in C.DOMAINS:
            hub = json.loads((d / f"hubness_{domain}_gte.json").read_text())
            alt = json.loads((d / f"profiles_alt_{domain}_gte.json").read_text())
            sel = hub["selected"]["raw"]
            arms = [sel["csls"], "raw_mp", sel["qbnorm"]]
            best = max(arms, key=lambda a: hub["val"]["exact"][a]["nDCG@10"])

            def test(j: dict, c: str) -> float:
                return j["test"]["exact"][c]["nDCG@10"]

            row = {
                "domain": domain,
                "seed": seed,
                "raw": test(hub, "raw"),
                "zca_train_users_a1.0": test(hub, "zca_train_users_a1.0"),
                "best_hub_arm": best,
                "best_hub": test(hub, best),
                "maxsim__raw": test(alt, "maxsim__raw"),
                "mean__zcaU": test(alt, "mean__zcaU"),
            }
            for col, (exp, family, tid) in CONTRASTS.items():
                s = stats[exp]
                m = s[
                    (s["domain"] == domain)
                    & (s["gt"] == "exact")
                    & (s["metric"] == "ndcg10")
                    & (s["family"] == family)
                    & (s["test"] == tid)
                ]
                assert len(m) == 1, (seed, domain, col, len(m))
                row[col] = C.verdict(m.iloc[0].to_dict())
            rows.append(row)
    out = pd.DataFrame(rows).sort_values(["domain", "seed"])
    out.to_csv(BASE / "multisplit_ipm.csv", index=False, float_format="%.6g")
    print(out.to_string(index=False))
    for col in CONTRASTS:
        print(f"\n{col}\n{out.groupby(['domain', col]).size().unstack(fill_value=0)}")


if __name__ == "__main__":
    main()

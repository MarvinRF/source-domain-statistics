"""
LaTeX macros and tables of the hubness-correction, multi-vector-profile, multi-split and latency
experiments, computed from ``results/granularity/`` only.

Usage (repository root):
    python -m experiments.figures.paper_ipm --out <dir>

Writes numbers_ipm.tex, NUMBERS_IPM.md and tab_{hubness,profiles,profiles_verdicts,ipm_encoders,
ipm_multisplit,latency}.tex (bare tabular blocks) into ``<dir>``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from experiments.figures import paper_numbers as pn
from experiments.figures import paper_tables as pt

GRAN, GL = pt.GRAN, pn.GL
PAIRS = {  # pair -> (macro suffix, row label)
    "music": ("Music", r"Books$\to$music"),
    "movies": ("Movies", r"Books$\to$movies"),
    "games": ("Games", r"Books$\to$games"),
    "movies2music": ("MovMus", r"Movies$\to$music"),
    "movies2games": ("MovGam", r"Movies$\to$games"),
}
DOM = ("music", "movies", "games")
ENCS = ("gte", "bge-large", "minilm", "nomic")
SEEDS = (42, 43, 44, 45, 46)
HUB = {"csls": ("CSLS", "Csls"), "mp": ("Mutual proximity", "Mp"), "qbnorm": ("QB-Norm", "Qb")}
ZCA = "zca_train_users_a1.0"


def csv(name: str) -> pd.DataFrame:
    return pd.read_csv(GRAN / f"{name}.csv")


def js(name: str) -> dict:
    return json.loads((GRAN / f"{name}.json").read_text())


def skew(x: float) -> str:
    return pn.f(x, 0 if x >= 10 else 1)


def k3(x: float) -> str:
    return pn.f(1e3 * x, 2)


def verdict(t: pd.Series) -> str:
    """better / ns / worse of the condition against the reference (Holm sign-flip p)."""
    if not t["p_holm_signflip"] < pt.ALPHA:
        return "ns"
    return "better" if t["mean_diff"] > 0 else "worse"


ARROW = {"better": pt.UP, "ns": "ns", "worse": pt.DOWN}
LETTER = {"better": "B", "ns": "ns", "worse": "W"}


def count(verdicts) -> str:
    v = list(verdicts)
    return f"{v.count('better')} / {v.count('ns')} / {v.count('worse')}"


class Run:
    """The files of one set of runs: the five pairs (GTE) or the music encoders."""

    def __init__(self, suffix: str = "") -> None:
        self.stats = {k: csv(f"stats_{k}{suffix}") for k in ("hubness", "profiles_alt")}
        self.summ = {k: csv(f"summary_{k}{suffix}") for k in self.stats}

    def rows(self, kind, **kw) -> pd.DataFrame:
        d = self.stats[kind]
        for k, v in kw.items():
            d = d[d[k] == v]
        assert len(d), (kind, kw)
        return d

    def V(self, kind, domain, test, gt="exact", metric="ndcg10", enc="gte") -> str:
        r = self.rows(kind, domain=domain, encoder=enc, test=test, gt=gt, metric=metric)
        assert len(r) == 1
        return verdict(r.iloc[0])

    def fam(self, kind, family, gt="exact", metric="ndcg10") -> list[str]:
        r = self.rows(kind, family=family, gt=gt, metric=metric)
        return [verdict(t) for _, t in r.iterrows()]

    def S(self, kind, domain, cond, enc="gte", col="ndcg10") -> float:
        d = self.summ[kind]
        r = d[(d["domain"] == domain) & (d["encoder"] == enc) & (d["condition"] == cond)]
        assert len(r) == 1, (kind, domain, enc, cond)
        return float(r.iloc[0][col])


def hub_arms(h: dict) -> dict[str, str]:
    """VAL-selected arms on the raw query."""
    return {"csls": h["selected"]["raw"]["csls"], "mp": "raw_mp",
            "qbnorm": h["selected"]["raw"]["qbnorm"]}  # fmt: skip


def param(arm: str) -> str:
    m = re.search(r"_([kb])(\d+)$", arm)
    return "" if not m else (r"$k{=}" if m[1] == "k" else r"$\beta{=}") + m[2] + "$"


def best_hub(R: Run, d: str, arms: dict, enc: str = "gte") -> str:
    """Hub method with the highest TEST exact nDCG@10 among the three selected arms."""
    return max(arms, key=lambda m: R.S("hubness", d, arms[m], enc))


def table(head: str, body: str, cols: str) -> str:
    t = pt.shrink_to_fit(pt.wrap(head + "\\midrule\n" + body, cols))
    assert not re.search(r"\bnan\b", t)
    return t.replace("\\footnotesize", "\\scriptsize")


def line(*cells: str) -> str:
    return " & ".join(cells) + " \\\\\n"


def bold_max(vals: list[float], cells: list[str], skip: int = 0) -> list[str]:
    """Bold the cells that print as the row maximum (the last ``skip`` cells do not compete)."""
    n = len(vals) - skip
    best = k3(max(vals[:n]))
    return [pt.bold(c, i < n and k3(vals[i]) == best) for i, c in enumerate(cells)]


# ─────────────────────────────────── macros ────────────────────────────────────


def build() -> dict:
    nums: dict[str, tuple[str, str, str]] = {}

    def N(name, value, source, key):
        assert name not in nums, name
        nums[name] = (str(value), GL + source, key)

    R, E = Run(), Run("_music_encoders")
    hub = {p: js(f"hubness_{p}_gte") for p in PAIRS}
    prof = {p: js(f"profiles_alt_{p}_gte") for p in PAIRS}
    skews = {"zca": [], "hub": [], "max": []}
    kmax = max(int(m[1]) for h in hub.values() for a in h["hubness_test"]
               if (m := re.search(r"csls_k(\d+)$", a)))  # fmt: skip
    bmax = max(int(m[1]) for h in hub.values() for a in h["hubness_test"]
               if (m := re.search(r"qbnorm_b(\d+)$", a)))  # fmt: skip

    for p, (X, _) in PAIRS.items():
        arms = hub_arms(hub[p])
        for m, (_, M) in HUB.items():
            N(f"Hb{M}{X}", pn.f(R.S("hubness", p, arms[m]), 4), "summary_hubness.csv",
              f"{p}/gte {arms[m]} ndcg10")  # fmt: skip
        b = arms[best_hub(R, p, arms)]
        sk = hub[p]["hubness_test"]
        N(f"HbSkewBest{X}", skew(sk[b]["skew_n10"]), f"hubness_{p}_gte.json",
          f"hubness_test.{b}.skew_n10")  # fmt: skip
        skews["hub"].append(sk[b]["skew_n10"])
        skews["zca"].append(sk[ZCA]["skew_n10"])
        skews["max"].append(prof[p]["hubness_test"]["maxsim__raw"]["skew_n10"])
        for tag, cond in (("Raw", "maxsim__raw"), ("ZcaB", "maxsim__zcaB")):
            N(f"PfMax{tag}{X}", pn.f(R.S("profiles_alt", p, cond), 4), "summary_profiles_alt.csv",
              f"{p}/gte {cond} ndcg10")  # fmt: skip
    for name, key, what in (("HbSkewZca", "zca", f"hubness_*_gte.json: {ZCA}"),
                            ("HbSkewHub", "hub", "hubness_*_gte.json: best hub arm of each pair"),
                            ("PfSkewMax", "max", "profiles_alt_*_gte.json: maxsim__raw")):  # fmt: skip
        for end, fn in (("Min", min), ("Max", max)):
            src, k = what.split(": ")
            N(name + end, skew(fn(skews[key])), src, f"hubness_test.skew_n10, {k}, {end} of 5 pairs")

    for name, fam, gt, metric in (
        ("HbQvsHubTally", "query_vs_hub", "exact", "ndcg10"),
        ("HbQvsHubRTally", "query_vs_hub", "exact", "r100"),
        ("HbQvsHubDtwoTally", "query_vs_hub", "d2", "ndcg10"),
        ("HbStackTally", "stacked", "exact", "ndcg10"),
        ("HbStackDtwoTally", "stacked", "d2", "ndcg10"),
        ("HbVsRawTally", "vs_raw", "exact", "ndcg10"),
    ):
        N(name, count(R.fam("hubness", fam, gt, metric)), "stats_hubness.csv",
          f"family {fam}, gt {gt}, {metric}: better / ns / worse")  # fmt: skip
    N("HbKMax", kmax, "hubness_*_gte.json", "largest k of the CSLS arms")
    N("HbBetaMax", bmax, "hubness_*_gte.json", "largest beta of the QB-Norm arms")
    N("HbKEdgeN", sum(h["selected"][q]["csls"].endswith(f"_k{kmax}") for h in hub.values()
                      for q in ("raw", "zU")), "hubness_*_gte.json",
      "selected.{raw,zU}.csls at the largest k, of 10 selections")  # fmt: skip

    encs = sorted(E.stats["hubness"]["encoder"].unique())
    assert encs == sorted(ENCS)
    src_h, src_p = "stats_hubness_music_encoders.csv", "stats_profiles_alt_music_encoders.csv"
    N("HbEncN", len(encs), src_h, "distinct encoders")
    N("HbEncAllThree", sum(all(v == "better" for v in
                               [verdict(t) for _, t in E.rows("hubness", encoder=e, family="query_vs_hub",
                                                              gt="exact", metric="ndcg10").iterrows()])
                           for e in ENCS), src_h,
      "encoders with query ZCA significantly better than CSLS, MP and QB-Norm (exact ndcg10)")  # fmt: skip
    for name, kind, test, want in (
        ("PfEncMaxBetter", "profiles_alt", "maxsim_vs_zcaU", "better"),
        ("PfEncSide", "profiles_alt", "maxsim:zcaB_vs_zcaC", "better"),
        ("PfEncMaxPopWorse", "profiles_alt", "maxsim_vs_popularity", "worse"),
    ):
        N(name, sum(E.V(kind, "music", test, enc=e) == want for e in ENCS), src_p,
          f"{test} exact ndcg10: encoders significantly {want}")  # fmt: skip

    src = "stats_profiles_alt.csv"
    for name, test, gt, metric in (
        ("PfMaxVsZcaTally", "maxsim_vs_zcaU", "exact", "ndcg10"),
        ("PfMaxVsZcaRTally", "maxsim_vs_zcaU", "exact", "r100"),
        ("PfMaxVsZcaDtwoTally", "maxsim_vs_zcaU", "d2", "ndcg10"),
        ("PfMaxVsPopTally", "maxsim_vs_popularity", "exact", "ndcg10"),
    ):
        N(name, count(R.V("profiles_alt", p, test, gt, metric) for p in PAIRS), src,
          f"{test}, gt {gt}, {metric}, 5 pairs: better / ns / worse")  # fmt: skip
    for name, gt in (("PfVsRefTally", "exact"), ("PfVsRefDtwoTally", "d2")):
        N(name, count(R.fam("profiles_alt", "vs_reference", gt)), src,
          f"family vs_reference, gt {gt}, ndcg10 (25 tests): better / ns / worse")  # fmt: skip
    for name, fam in (("Max", "maxsim_side"), ("Kcent", "kcent_side"), ("Rec", "recency_sel_side")):
        N(f"PfSide{name}Tally", count(R.fam("profiles_alt", fam)), src,
          f"family {fam}, exact ndcg10: better / ns / worse")  # fmt: skip
    N("PfSideDtwoTally", count(v for f in ("maxsim_side", "kcent_side", "recency_sel_side")
                               for v in R.fam("profiles_alt", f, "d2")), src,
      "families maxsim_side + kcent_side + recency_sel_side, d2 ndcg10: better / ns / worse")  # fmt: skip
    taus = [float(a["selected"]["lme_sel"].split("_t")[1]) for a in prof.values()]
    ms = {int(a["selected"]["topm_sel"].removeprefix("topm")) for a in prof.values()}
    assert len(ms) == 1, f"selected m is not constant: {ms}"
    for name, v, k in (("PfTauMin", min(taus), "lme_sel (min)"), ("PfTauMax", max(taus), "lme_sel (max)"),
                       ("PfTopM", ms.pop(), "topm_sel")):  # fmt: skip
        N(name, f"{v:g}", "profiles_alt_*_gte.json", f"selected.{k}")
    sig = [R.rows("profiles_alt", domain=p, test="maxsim_vs_zcaU", gt="exact", metric="ndcg10").iloc[0]
           for p in PAIRS]  # fmt: skip
    gains = [100 * (t["mean_cond"] / t["mean_ref"] - 1) for t in sig if verdict(t) != "ns"]
    for end, fn in (("Min", min), ("Max", max)):
        N(f"PfMaxGain{end}", pn.f(fn(gains), 0), src,
          f"maxsim_vs_zcaU exact ndcg10, mean_cond/mean_ref-1 in %, {end} over significant pairs")  # fmt: skip

    ms_ = csv("multisplit_ipm")
    assert sorted(ms_["seed"].unique()) == list(SEEDS) and len(ms_) == len(SEEDS) * len(DOM)
    src = "multisplit_ipm.csv"
    for d in DOM:
        X, g = PAIRS[d][0], ms_[ms_["domain"] == d]
        for M, col in (("Csls", "zca_vs_csls"), ("Mp", "zca_vs_mp"), ("Qb", "zca_vs_qbnorm")):
            N(f"MsHb{M}{X}", (g[col] == "better").sum(), src, f"{d}: splits with {col} = better")
        for name, col in (("MsPfMax", "maxsim_vs_zcaU"), ("MsPfSideMax", "maxsim_zcaB_vs_zcaC"),
                          ("MsPfSideKcent", "kcent_zcaB_vs_zcaC")):  # fmt: skip
            N(name + X, (g[col] == "better").sum(), src, f"{d}: splits with {col} = better")
    N("MsPfMaxWorseAll", (ms_["maxsim_vs_zcaU"] == "worse").sum(), src,
      "splits x domains with maxsim_vs_zcaU = worse")  # fmt: skip

    lat = {d: js(f"latency_{d}") for d in ("music", "movies")}
    ex, hn = [], []
    for d, j in lat.items():
        X, t = PAIRS[d][0], j["1_thread"]
        h = t["hnsw"]
        for name, v, nd, k in (
            ("LatExSingle", t["exact_single"]["ms_per_user"], 1, "exact_single.ms_per_user"),
            ("LatExMax", t["exact_maxsim"]["ms_per_user"], 1, "exact_maxsim.ms_per_user"),
            ("LatHnSingle", h["single_ef64"]["ms_per_user"], 2, "hnsw.single_ef64.ms_per_user"),
            ("LatHnMax", h["maxsim_ef64"]["ms_per_user"], 2, "hnsw.maxsim_ef64.ms_per_user"),
            ("LatHnRecSingle", h["single_ef64"]["recall@100"], 2, "hnsw.single_ef64.recall@100"),
            ("LatHnRecMax", h["maxsim_ef64"]["recall@100"], 2, "hnsw.maxsim_ef64.recall@100"),
        ):
            N(name + X, pn.f(v, nd), f"latency_{d}.json", f"1_thread.{k}")
        ex.append(t["exact_maxsim"]["ms_per_user"] / t["exact_single"]["ms_per_user"])
        hn.append(h["maxsim_ef64"]["ms_per_user"] / h["single_ef64"]["ms_per_user"])
    for name, v in (("LatExRatio", ex), ("LatHnRatio", hn)):
        for end, fn in (("Min", min), ("Max", max)):
            N(name + end, pn.f(fn(v), 1), "latency_{music,movies}.json",
              f"1_thread max-sim / single ms_per_user, {end}")  # fmt: skip
    users = {e["n_users"] for j in lat.values() for t in ("1_thread", "default_threads")
             for e in j[t].values()}  # fmt: skip
    threads = {j["default_threads"]["hnsw"]["faiss_threads"] for j in lat.values()}
    assert len(users) == 1 and len(threads) == 1
    N("LatUsers", pn.th(users.pop()), "latency_{music,movies}.json", "n_users")
    N("LatThreads", threads.pop(), "latency_{music,movies}.json", "default_threads.hnsw.faiss_threads")
    return nums


# ─────────────────────────────────── tables ────────────────────────────────────


def tab_hubness() -> str:
    R = Run()
    head = (r"& \multicolumn{7}{c}{exact nDCG@10 ($\times10^{3}$)} & \multicolumn{3}{c}{Skewness of $N_{10}$} \\"
            "\n" r"\cmidrule(lr){2-8}\cmidrule(lr){9-11}" "\n"
            + line("Pair", "Raw", r"Query ZCA (users)", "CSLS", "", "Mutual proximity",
                   "QB-Norm", "", "Raw", "Query ZCA", "Best hub"))  # fmt: skip
    body = ""
    for p, (_, label) in PAIRS.items():
        h = js(f"hubness_{p}_gte")
        arms = hub_arms(h)
        vals = [R.S("hubness", p, c) for c in ("raw", ZCA, *arms.values())]
        marks = [""] * 2  # raw and query ZCA carry no marker
        for m in arms:  # the test is query ZCA against the hub arm: flip it for the hub column
            v = R.V("hubness", p, f"zU_query_vs_raw_{m}")
            marks.append({"better": pt.DOWN, "worse": pt.UP, "ns": ""}[v])
        c = [x + m for x, m in zip(bold_max(vals, [k3(v) for v in vals]), marks, strict=True)]
        sk = h["hubness_test"]
        body += line(label, c[0], c[1], c[2], param(arms["csls"]), c[3], c[4],
                     param(arms["qbnorm"]),
                     *(skew(sk[a]["skew_n10"]) for a in ("raw", ZCA, arms[best_hub(R, p, arms)])))  # fmt: skip
    return table(head, body, "lrrrlrrlrrr")


PF_COLS = ("Mean raw", "Mean + query ZCA", "Rec. raw", "Rec. zcaB", "Max raw", "Max zcaB",
           "$k$-c. raw", "$k$-c. zcaB", "Popularity")  # fmt: skip


def tab_profiles() -> str:
    R = Run()
    head = line("Pair", *PF_COLS, "Side rule")
    body = ""
    for p, (_, label) in PAIRS.items():
        r = js(f"profiles_alt_{p}_gte")["selected"]["recency"]
        conds = ("mean__raw", "mean__zcaU", f"{r}__raw", f"{r}__zcaB", "maxsim__raw",
                 "maxsim__zcaB", "kcent__raw", "kcent__zcaB", "popularity")  # fmt: skip
        vals = [R.S("profiles_alt", p, c) for c in conds]
        c = bold_max(vals, [k3(v) for v in vals], skip=1)
        v = R.V("profiles_alt", p, "maxsim_vs_zcaU")
        c[4] += "" if v == "ns" else ARROW[v]
        side = "/".join(LETTER[R.V("profiles_alt", p, f"{t}:zcaB_vs_zcaC")]
                        for t in ("recency_sel", "maxsim", "kcent"))  # fmt: skip
        body += line(label, *c, side)
    return table(head, body, "l" + "r" * 9 + "c")


def tab_profiles_verdicts() -> str:
    R = Run()
    cols = (("exact", "ndcg10"), ("exact", "r100"), ("d2", "ndcg10"))
    head = (line("", *(rf"\multicolumn{{3}}{{c}}{{{lab}}}" for _, lab in PAIRS.values()))
            + "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(5)) + "\n"
            + line("Test", *["nDCG", "R@100", "d2"] * 5))  # fmt: skip
    body = ""
    for test, label in (("maxsim_vs_zcaU", "Max-sim vs mean + query ZCA"),
                        ("lme_sel_vs_zcaU", "LME vs mean + query ZCA"),
                        ("topm_sel_vs_zcaU", "Top-$m$ vs mean + query ZCA"),
                        ("kcent_vs_zcaU", "$k$-centroids vs mean + query ZCA"),
                        ("maxsim_vs_popularity", "Max-sim vs popularity")):  # fmt: skip
        body += line(label, *(ARROW[R.V("profiles_alt", p, test, g, m)] for p in PAIRS for g, m in cols))
    body += "\\midrule\n"
    cells = []
    for p in PAIRS:
        s = js(f"profiles_alt_{p}_gte")["selected"]
        tau, m = s["lme_sel"].split("_t")[1], s["topm_sel"].removeprefix("topm")
        cells.append(rf"\multicolumn{{3}}{{c}}{{$\tau{{=}}{tau}$, $m{{=}}{m}$}}")
    body += line("Selected on validation", *cells)
    return table(head, body, "l" + "c" * 15)


def tab_ipm_encoders() -> str:
    R = Run("_music_encoders")
    head = line("Encoder", "Raw", "Query ZCA", "Best hub method", "Max raw", "Max zcaB",
                "vs CSLS", "vs MP", "vs QB", "Max vs ZCA", "Side rule")  # fmt: skip
    body = ""
    for e in ENCS:
        arms = hub_arms(js(f"hubness_music_{e}"))
        b = best_hub(R, "music", arms, e)
        vals = [R.S("hubness", "music", "raw", e), R.S("hubness", "music", ZCA, e),
                R.S("hubness", "music", arms[b], e), R.S("profiles_alt", "music", "maxsim__raw", e),
                R.S("profiles_alt", "music", "maxsim__zcaB", e)]  # fmt: skip
        c = bold_max(vals, [k3(v) for v in vals])
        c[2] = f"{HUB[b][0]} {c[2]}"
        body += line(pt.ENC_LABEL[e], *c,
                     *(ARROW[R.V("hubness", "music", f"zU_query_vs_raw_{m}", enc=e)] for m in HUB),
                     ARROW[R.V("profiles_alt", "music", "maxsim_vs_zcaU", enc=e)],
                     LETTER[R.V("profiles_alt", "music", "maxsim:zcaB_vs_zcaC", enc=e)])  # fmt: skip
    return table(head, body, "lrrrrrccccc")


def tab_ipm_multisplit() -> str:
    ms = csv("multisplit_ipm")
    g = {d: ms[ms["domain"] == d] for d in DOM}
    head = line("Contrast (better / ns / worse over 5 splits)", *(PAIRS[d][0] for d in DOM))
    body = ""
    for col, label in (("zca_vs_csls", "Query ZCA vs CSLS"), ("zca_vs_mp", "Query ZCA vs mutual proximity"),
                       ("zca_vs_qbnorm", "Query ZCA vs QB-Norm"),
                       ("maxsim_vs_zcaU", "Max-sim raw vs mean + query ZCA"),
                       ("maxsim_zcaB_vs_zcaC", "Max-sim: zcaB vs zcaC"),
                       ("kcent_zcaB_vs_zcaC", "$k$-centroids: zcaB vs zcaC")):  # fmt: skip
        body += line(label, *(count(g[d][col]) for d in DOM))
    body += "\\midrule\n" + r"\multicolumn{4}{l}{exact nDCG@10 ($\times10^{3}$), min--max over splits} \\" + "\n"
    for col, label in (("raw", "Raw"), (ZCA, "Query ZCA"), ("best_hub", "Best hub arm"),
                       ("maxsim__raw", "Max-sim raw")):  # fmt: skip
        body += line(label, *(f"{k3(g[d][col].min())}--{k3(g[d][col].max())}" for d in DOM))
    return table(head, body, "lccc")


def tab_latency() -> str:
    lat = [js(f"latency_{d}") for d in ("music", "movies")]
    T = ("1_thread", "default_threads")
    head = (line("", r"\multicolumn{3}{c}{Music}", r"\multicolumn{3}{c}{Movies}")
            + r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n"
            + line("Search", *["ms/user, 1 thr.", "ms/user, default", "R@100"] * 2))  # fmt: skip
    body = ""
    for label, path in (("Exact, single vector", ("exact_single",)), ("Exact, max-sim", ("exact_maxsim",)),
                        *((f"HNSW {n}, ef={ef}", ("hnsw", f"{k}_ef{ef}")) for ef in (64, 256)
                          for k, n in (("single", "single vector"), ("maxsim", "max-sim")))):  # fmt: skip
        cells = []
        for j in lat:
            one, dflt = (j[t] for t in T)
            for k in path:
                one, dflt = one[k], dflt[k]
            cells += [pn.f(one["ms_per_user"], 2), pn.f(dflt["ms_per_user"], 2),
                      pn.f(one["recall@100"], 2) if "recall@100" in one else "--"]  # fmt: skip
        body += line(label, *cells)
    body += "\\midrule\n"
    for label, sec, key, nd in (("HNSW build time (s)", "hnsw", "build_s", 1),
                                ("HNSW index, serialised (MB)", "hnsw", "index_serialized_mb", 0),
                                ("Peak RSS, HNSW (MB)", "hnsw", "peak_rss_mb", 0),
                                ("Peak RSS, exact single (MB)", "exact_single", "peak_rss_mb", 0),
                                ("Peak RSS, exact max-sim (MB)", "exact_maxsim", "peak_rss_mb", 0)):  # fmt: skip
        body += line(label, *(c for j in lat for c in (*(pn.f(j[t][sec][key], nd) for t in T), "")))
    return table(head, body, "lrrrrrr")


TABLES = (tab_hubness, tab_profiles, tab_profiles_verdicts, tab_ipm_encoders, tab_ipm_multisplit,
          tab_latency)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, type=Path, help="output directory")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    nums = build()
    head = "% Written by experiments/figures/paper_ipm.py from the result files. Do not edit.\n"
    (out / "numbers_ipm.tex").write_text(
        head + "".join(f"\\newcommand{{\\num{n}}}{{{nums[n][0]}}}\n" for n in sorted(nums))
    )
    md = ["# NUMBERS_IPM.md\n", "| Macro | As printed | Source file | Key / computation |", "|---|---|---|---|"]
    md += [f"| `\\num{n}` | `{v}` | `{s}` | {k} |" for n, (v, s, k) in sorted(nums.items())]
    (out / "NUMBERS_IPM.md").write_text("\n".join(md) + "\n")
    for fn in TABLES:
        (out / f"{fn.__name__}.tex").write_text(fn())
    print(f"wrote {len(nums)} macros and {len(TABLES)} tables to {out}")


if __name__ == "__main__":
    main()

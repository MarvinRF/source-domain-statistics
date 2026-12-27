"""
Dataset description of the article: counts of users, items and positive ratings of the five
source-target pairs, and the relative gain of the query correction, computed from ``data/raw``, ``data/splits`` and the run files.

Usage (repository root; needs the prepared data, see docs/DATA.md):
    python -m experiments.figures.paper_dataset --out <dir>

Writes tab_dataset.tex (bare tabular block) and numbers_dataset.tex into ``<dir>``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from acw.settings import ROOT
from experiments.figures import paper_tables as pt

PAIRS = {  # pair -> (macro suffix, source, target)
    "music": ("Music", "Books", "Music"),
    "movies": ("Movies", "Books", "Movies"),
    "games": ("Games", "Books", "Games"),
    "movies2music": ("MovMus", "Movies", "Music"),
    "movies2games": ("MovGam", "Movies", "Games"),
}
BOOKS = ("music", "movies", "games")


def load(path: Path):
    return json.loads(path.read_text())


def pair_stats(pair: str) -> tuple[dict, set]:
    raw = ROOT / "data" / "raw" / ("" if pair == "music" else pair)
    hist, gt = load(raw / "user_book_history.json"), load(raw / "ground_truth_real.json")
    split = {
        k: load(ROOT / "data" / "splits" / f"{pair}_{k}.json") for k in ("train", "val", "test")
    }
    users = set().union(*split.values())
    run = load(pt.GRAN / f"{pair}_gte_titlecat.json")
    n_items = pt.mech_json(pair.split("2")[-1])["A"]["catalog"]["raw"]["n"]
    score = {k: v["nDCG@10"] for k, v in run["means"]["test"]["exact"].items() if "nDCG@10" in v}
    n_src, n_tgt = sum(len(hist[u]) for u in users), sum(len(gt[u]) for u in users)
    s = {
        "users": len(users),
        **{k: len(v) for k, v in split.items()},
        "test_eval": run["n_eval_users"]["test"],
        "items": n_items,
        "src": n_src,
        "tgt": n_tgt,
        "mean_src": n_src / len(users),
        "mean_tgt": n_tgt / len(users),
        "med_src": median(len(hist[u]) for u in users),
        "med_tgt": median(len(gt[u]) for u in users),
        "pooled": run["mean_books_pooled_eval"]["test"],
        "density": 100 * sum(len(set(gt[u])) for u in users) / (len(users) * n_items),
        "gain": 100 * (score["zca_profile"] / score["raw"] - 1),
        "gain_cat": 100 * (score["zca_catalog_a1.0"] / score["raw"] - 1),
    }
    assert sum(len(v) for v in split.values()) == len(users), "splits overlap"
    return s, users


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    st, users = {}, {}
    for p in PAIRS:
        st[p], users[p] = pair_stats(p)
    n_src_items = {
        "Books": len(load(ROOT / "data/processed/book_id_to_idx.json")),
        "Movies": st["movies"]["items"],
    }

    def row(label: str, f) -> str:
        return f"{label} & " + " & ".join(f(p) for p in PAIRS) + " \\\\\n"

    def n(key: str):
        return lambda p: f"{st[p][key]:,}"

    body = " & \\multicolumn{3}{c}{Source: books} & \\multicolumn{2}{c}{Source: movies} \\\\\n"
    body += "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n"
    body += row("Target domain", lambda p: PAIRS[p][2]) + "\\midrule\n"
    body += row("Users", n("users"))
    body += row("\\quad training", n("train"))
    body += row("\\quad validation", n("val"))
    body += row("\\quad test", n("test"))
    body += row("\\quad test, evaluated", n("test_eval"))
    body += "\\midrule\n"
    body += row("Source catalog (embedded items)", lambda p: f"{n_src_items[PAIRS[p][1]]:,}")
    body += row("Target catalog (items ranked per user)", n("items"))
    body += "\\midrule\n"
    body += row("Positive ratings, source domain", n("src"))
    body += row("Positive ratings, target domain", n("tgt"))
    body += row(
        "Source items per user, mean (median)",
        lambda p: f"{st[p]['mean_src']:.1f} ({st[p]['med_src']:.0f})",
    )
    body += row(
        "Target items per user, mean (median)",
        lambda p: f"{st[p]['mean_tgt']:.1f} ({st[p]['med_tgt']:.0f})",
    )
    body += row(
        "Source items pooled in the profile, mean (test)", lambda p: f"{st[p]['pooled']:.1f}"
    )
    body += row("Density of the target matrix (\\%)", lambda p: f"{st[p]['density']:.3f}")
    (out / "tab_dataset.tex").write_text(
        "\\begingroup\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lrrrrr}\n\\toprule\n"
        + body
        + "\\bottomrule\n\\end{tabular*}\n\\endgroup\n"
    )

    def big(x: int) -> str:
        return f"{x:,}".replace(",", "{,}")

    macros = {
        "numDsUsersUnique": big(len(set().union(*(users[p] for p in BOOKS)))),
        "numDsUsersAll": big(len(set().union(*users.values()))),
        "numDsTestEvalBooks": big(sum(st[p]["test_eval"] for p in BOOKS)),
        "numDsTestEvalAll": big(sum(st[p]["test_eval"] for p in PAIRS)),
        "numDsTargetRatings": big(sum(st[p]["tgt"] for p in BOOKS)),
        "numDsTargetItems": big(sum(st[p]["items"] for p in BOOKS)),
        "numDsSourceBooks": big(n_src_items["Books"]),
        "numDsDensityMin": f"{min(st[p]['density'] for p in PAIRS):.3f}",
        "numDsDensityMax": f"{max(st[p]['density'] for p in PAIRS):.3f}",
        "numQzcaGainMin": f"{min(st[p]['gain'] for p in PAIRS):.0f}",
        "numQzcaGainMax": f"{max(st[p]['gain'] for p in PAIRS):.0f}",
        **{f"numQzcaGain{PAIRS[p][0]}": f"{st[p]['gain']:.0f}" for p in PAIRS},
        **{f"numDsTestEval{PAIRS[p][0]}": big(st[p]["test_eval"]) for p in PAIRS},
        **{f"numDsUsers{PAIRS[p][0]}": big(st[p]["users"]) for p in PAIRS},
        **{f"numDsItems{PAIRS[p][0]}": big(st[p]["items"]) for p in BOOKS},
    }
    (out / "numbers_dataset.tex").write_text(
        "% Written by experiments/figures/paper_dataset.py from the prepared data. Do not edit.\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items()))
    )


if __name__ == "__main__":
    main()

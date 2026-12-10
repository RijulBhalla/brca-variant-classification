"""Robustness of the headline comparisons on the external (saturation-editing) test sets.

Usage:
  python robustness.py --preds results/brca2/b2_predictions.csv results/reverse/rv_predictions.csv ^
      --names BRCA2 BRCA1 --variants brca2_strong/brca2_variants.csv findlay/findlay_variants.csv ^
      --annotations annotations.csv findlay/annotations_findlay.csv brca2/annotations_brca2.csv ^
      --out results/robust [--models lgbm lr --settings predictors independent --boot 2000]

Fixes three weaknesses of the earlier tables:
  1. Nucleotide variants with the same protein change share their features and (almost always) their label, so
     they are not independent. Every analysis here first collapses each test table to ONE row per protein change
     (mean probability, mean AlphaMissense, majority label), and the bootstrap resamples those rows.
  2. Model-versus-AlphaMissense and scheme B-versus-A differences are PAIRED: the same resampled variants are used
     for every score, on the variants that have an AlphaMissense score.
  3. Seed variability: AUPRC of scheme A and B for each repeat of the prediction files (mean and SD across repeats).
Scheme letters: A = ClinVar from other genes, B = A + the other gene's functional labels (picked by the letter
before the first underscore in the scheme name).

Outputs:
  rb_main.csv       per gene / setting / model: AUPRC of A, B and AlphaMissense with 95% CIs; paired differences
                    B-AM, A-AM, B-A with CIs and the bootstrap probability that the difference is > 0
  rb_subgroups.csv  the same B-versus-AlphaMissense comparison within regions, domains and substitution types
                    (headline setting/model only; groups with fewer than --min-pos positives are skipped)
  rb_repeats.csv    per-repeat AUPRC (seed variability)
  rb_summary.txt    the main table in readable form."""

import argparse
import os

import numpy as np
import pandas as pd

from error_analysis import CLASS, DOMAINS, aa1
from modeling import load_annotations
from research_v2 import pub_score


def ap(y, s):
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    tp = np.cumsum(ys)
    return float((tp / np.arange(1, len(ys) + 1) * ys).sum() / max(ys.sum(), 1))


def paired(y, scores, n_boot, rng):
    """scores: dict name -> array. Returns point AUPRC, CI, and pairwise-difference CIs (resampling rows)."""
    names = list(scores)
    point = {k: ap(y, v) for k, v in scores.items()}
    boots = {k: [] for k in names}
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        for k in names:
            boots[k].append(ap(y[i], scores[k][i]))
    boots = {k: np.array(v) for k, v in boots.items()}
    ci = {k: (np.quantile(v, 0.025), np.quantile(v, 0.975)) for k, v in boots.items()}
    return point, ci, boots


def diff_stats(boots, a, b, point):
    d = boots[a] - boots[b]
    return {"diff": point[a] - point[b], "lo": float(np.quantile(d, 0.025)), "hi": float(np.quantile(d, 0.975)),
            "p_gt0": float(np.mean(d > 0))}


def collapse(m):
    pk = m["pos"].astype(str) + m["ref_aa"].astype(str) + m["alt_aa"].astype(str)
    m = m.assign(_k=pk)
    agg = {c: (c, "mean") for c in m.columns if c.startswith("p_")}
    out = m.groupby("_k", as_index=False).agg(label=("label", "mean"), am=("am", "mean"), pos=("pos", "first"),
                                              ref_aa=("ref_aa", "first"), alt_aa=("alt_aa", "first"), **agg)
    out["label"] = (out["label"] >= 0.5).astype(int)
    return out


def main(a):
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    ann = load_annotations(a.annotations).set_index("variant_key")
    main_rows, sub_rows, rep_rows, lines = [], [], [], []
    for path, gene, vpath in zip(a.preds, a.names, a.variants):
        d = pd.read_csv(path)
        v = pd.read_csv(vpath)[["variant_key", "pos", "ref_aa", "alt_aa"]].drop_duplicates("variant_key")
        d = d.assign(sch=d["scheme"].str.split("_").str[0])
        for (st, mod), g in d[d["sch"].isin(["A", "B"])].groupby(["setting", "model"]):
            if st not in a.settings or mod not in a.models:
                continue
            for sch, gs in g.groupby("sch"):          # per-repeat AUPRC on uncollapsed rows
                for rep, gr in gs.groupby("repeat"):
                    rep_rows.append({"test_gene": gene, "setting": st, "model": mod, "scheme": sch, "repeat": rep,
                                     "auprc": ap(gr["label"].to_numpy().astype(int), gr[f"p_{a.cal}"].to_numpy())})
            w = g.groupby(["sch", "variant_key"])[f"p_{a.cal}"].mean().unstack(0).add_prefix("p_").reset_index()
            lab = g.groupby("variant_key")["label"].first().reset_index()
            m = lab.merge(w, on="variant_key").merge(v, on="variant_key", how="left")
            m["am"] = pub_score("AlphaMissense", m["variant_key"].to_numpy(), ann).astype(float)
            n_rows = len(m)
            m = m[np.isfinite(m["am"])]
            c = collapse(m)
            y = c["label"].to_numpy().astype(int)
            scores = {"A": c["p_A"].to_numpy(), "B": c["p_B"].to_numpy(), "AlphaMissense": c["am"].to_numpy()}
            point, ci, boots = paired(y, scores, a.boot, rng)
            row = {"test_gene": gene, "setting": st, "model": mod, "n_rows": n_rows, "n_protein_changes": len(c),
                   "prevalence": float(y.mean())}
            for k in scores:
                row[f"auprc_{k}"] = point[k]; row[f"auprc_{k}_lo"], row[f"auprc_{k}_hi"] = ci[k]
            for x, z in (("B", "AlphaMissense"), ("A", "AlphaMissense"), ("B", "A")):
                s = diff_stats(boots, x, z, point)
                row.update({f"d_{x}_minus_{z}": s["diff"], f"d_{x}_minus_{z}_lo": s["lo"],
                            f"d_{x}_minus_{z}_hi": s["hi"], f"p_{x}_gt_{z}": s["p_gt0"]})
            main_rows.append(row)

            if st == a.headline_setting and mod == a.headline_model:   # subgroup comparisons
                c["ref1"], c["alt1"] = c["ref_aa"].map(aa1), c["alt_aa"].map(aa1)
                c["region"] = ((c["pos"] // a.bin) * a.bin).astype(int).astype(str)
                c["change"] = np.where(c["ref1"].map(CLASS) == c["alt1"].map(CLASS), "same class", "class change")
                c["flag"] = np.select([c["alt1"] == "P", c["ref1"] == "G"], ["to proline", "from glycine"], "other")
                groups = [("region", k, c["region"] == k) for k in sorted(c["region"].unique(), key=int)]
                groups += [("change", k, c["change"] == k) for k in c["change"].unique()]
                groups += [("flag", k, c["flag"] == k) for k in ("to proline", "from glycine")]
                groups += [("domain", f"{nm} ({s0}-{e0})", (c["pos"] >= s0) & (c["pos"] <= e0))
                           for gn, nm, s0, e0 in DOMAINS if gn == gene]
                for kind, key, mask in groups:
                    yy = y[mask.to_numpy()]
                    if yy.sum() < a.min_pos or len(yy) - yy.sum() < a.min_pos:
                        continue
                    sc = {"B": scores["B"][mask.to_numpy()], "AlphaMissense": scores["AlphaMissense"][mask.to_numpy()]}
                    pt, cc, bb = paired(yy, sc, a.boot, rng)
                    s = diff_stats(bb, "B", "AlphaMissense", pt)
                    sub_rows.append({"test_gene": gene, "setting": st, "model": mod, "kind": kind, "group": key,
                                     "n": len(yy), "n_pos": int(yy.sum()), "auprc_B": pt["B"], "auprc_AM": pt["AlphaMissense"],
                                     "diff": s["diff"], "lo": s["lo"], "hi": s["hi"], "p_gt0": s["p_gt0"]})
    M = pd.DataFrame(main_rows); M.to_csv(f"{a.out}/rb_main.csv", index=False)
    S = pd.DataFrame(sub_rows); S.to_csv(f"{a.out}/rb_subgroups.csv", index=False)
    R = pd.DataFrame(rep_rows); R.to_csv(f"{a.out}/rb_repeats.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    def fmt(x, lo, hi):
        return f"{x:.3f} [{lo:.3f}, {hi:.3f}]"
    t = pd.DataFrame({
        "gene": M["test_gene"], "setting": M["setting"], "model": M["model"], "n_pc": M["n_protein_changes"],
        "A": [fmt(r.auprc_A, r.auprc_A_lo, r.auprc_A_hi) for r in M.itertuples()],
        "B": [fmt(r.auprc_B, r.auprc_B_lo, r.auprc_B_hi) for r in M.itertuples()],
        "AlphaMissense": [fmt(r.auprc_AlphaMissense, r.auprc_AlphaMissense_lo, r.auprc_AlphaMissense_hi) for r in M.itertuples()],
        "B-AM": [fmt(r.d_B_minus_AlphaMissense, r.d_B_minus_AlphaMissense_lo, r.d_B_minus_AlphaMissense_hi) for r in M.itertuples()],
        "B-A": [fmt(r.d_B_minus_A, r.d_B_minus_A_lo, r.d_B_minus_A_hi) for r in M.itertuples()]})
    s1 = "=== AUPRC (collapsed to protein changes; AlphaMissense-scored variants only; paired 95% bootstrap CIs) ===\n" + t.to_string(index=False)
    sd = R.groupby(["test_gene", "setting", "model", "scheme"])["auprc"].agg(["mean", "std", "count"]).round(3)
    s2 = "\n=== Seed variability (per-repeat AUPRC, uncollapsed) ===\n" + sd.to_string()
    s3 = ""
    if len(S):
        s3 = f"\n=== B minus AlphaMissense within subgroups ({a.headline_model}, {a.headline_setting}) ===\n" + \
             S[["test_gene", "kind", "group", "n", "n_pos", "auprc_B", "auprc_AM", "diff", "lo", "hi", "p_gt0"]].round(3).to_string(index=False)
    txt = s1 + s2 + s3
    print(txt); open(f"{a.out}/rb_summary.txt", "w").write(txt)
    print(f"\nWrote results to {a.out}")


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--preds", nargs="+", required=True)
    ap_.add_argument("--names", nargs="+", required=True)
    ap_.add_argument("--variants", nargs="+", required=True)
    ap_.add_argument("--annotations", nargs="+", required=True)
    ap_.add_argument("--out", default="results/robust")
    ap_.add_argument("--models", nargs="+", default=["lgbm", "lr"])
    ap_.add_argument("--settings", nargs="+", default=["predictors", "independent"])
    ap_.add_argument("--headline-model", default="lgbm")
    ap_.add_argument("--headline-setting", default="predictors")
    ap_.add_argument("--cal", default="platt", choices=["raw", "platt", "isotonic"])
    ap_.add_argument("--boot", type=int, default=2000)
    ap_.add_argument("--bin", type=int, default=100)
    ap_.add_argument("--min-pos", type=int, default=15)
    ap_.add_argument("--seed", type=int, default=0)
    args = ap_.parse_args()
    assert len(args.preds) == len(args.names) == len(args.variants), "--preds, --names, --variants must align"
    main(args)
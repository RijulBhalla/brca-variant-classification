"""Learning curve for ONE target functional set, plus a size-matched test of 'functional labels vs more data'.
New script (label_learning_curve.py is unchanged). Companion to eval_external.py.

Usage, target CHEK2, label sources = the BRCA1 and BRCA2 editing sets pooled:
  python src/label_curve_external.py --labeled data/labeled.csv --annotations data/annotations.csv ^
      --sge findlay=data/findlay_variants.csv,data/annotations_findlay.csv ^
            brca2=data/brca2_variants.csv,data/annotations_brca2.csv ^
            chek2=data/chek2_variants.csv,data/annotations_chek2.csv ^
      --target chek2 --out results/chek2_curve [--models lgbm --settings predictors --reps 5 --no-tune]

Training sets (the target gene is never used in any form):
  base      ClinVar labels of all genes except the target gene (scheme A when n = 0)
  plain     base + n functional labels drawn at random (class-stratified, >= 2 of each) from the source sets
  upweight  as plain, but the functional rows are replicated so they weigh as much as the base rows when n is small
  only      n functional labels ALONE, no ClinVar. With n = len(base) this is the size-matched control: same number
            of training rows as scheme A, but functional instead of ClinVar labels. If 'only' at that size beats A,
            the gain is not just 'more rows'.
Reported per n: AUPRC, AUROC, Brier, ECE of Platt-calibrated probabilities (mean and sd over --reps redraws), the
AlphaMissense reference AUPRC on the same variants, and <tag>_size_matched.csv comparing A, only(n=len(base)) and
plain(n=len(base)) at the same number of functional labels.
Also <tag>_paired.csv: residue-clustered paired bootstrap of only/plain vs A, A with a base-rate shift, and AlphaMissense.
Columns seeds_same_sign / n_seeds / rule_met implement the plan's rule: interval excludes 0 AND the sign holds in every seed.
Outputs: <tag>_runs.csv, <tag>_summary.csv, <tag>_reference.csv, <tag>_size_matched.csv, <tag>_fig.png/.pdf."""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from evaluate import all_metrics, ece
from modeling import build_features, fit_predict, load_annotations
from research_v2 import SETTINGS, pub_score
from splits import region_groups

COLS = ["variant_key", "gene", "pos", "ref_aa", "alt_aa", "label"]


def stratified_subset(idx, y, n, rng):
    if n >= len(idx):
        return idx
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    k_pos = int(np.clip(round(n * len(pos) / len(idx)), 2, min(len(pos), n - 2)))
    k_neg = n - k_pos
    return np.concatenate([rng.choice(pos, k_pos, replace=False), rng.choice(neg, min(k_neg, len(neg)), replace=False)])


def parse_sge(items):
    out = {}
    for it in items:
        try:
            name, rest = it.split("=", 1)
            v, an = rest.split(",", 1)
        except ValueError:
            raise SystemExit(f"--sge items look like NAME=variants.csv,annotations.csv (got '{it}')")
        out[name] = (v, an)
    return out


def main(a):
    os.makedirs(a.out, exist_ok=True)
    tag = a.tag or a.target
    sge = parse_sge(a.sge)
    if a.target not in sge:
        raise SystemExit(f"--target {a.target} must be one of {list(sge)}")
    lab = pd.read_csv(a.labeled)[COLS]
    parts, tkeys = [lab.assign(source="clinvar")], set()
    for name, (vp, _) in sge.items():
        d = pd.read_csv(vp)
        parts.append(d[COLS].assign(source=name))
        if name == a.target:
            tkeys = set(d["variant_key"])
    comb = pd.concat(parts, ignore_index=True)
    ann = load_annotations([a.annotations] + [an for _, an in sge.values()])
    ann_i = ann.set_index("variant_key")
    y = comb["label"].to_numpy().astype(int)
    genes, src, keys = comb["gene"].to_numpy(), comb["source"].to_numpy(), comb["variant_key"].to_numpy()
    groups = region_groups(comb)
    te = np.where(src == a.target)[0]
    tgene = np.unique(genes[te])[0]
    others = [n for n in sge if n != a.target]
    source = np.where(np.isin(src, others))[0]
    base = np.where((src == "clinvar") & (genes != tgene) & ~np.isin(keys, list(tkeys)))[0]
    Xs = {s: build_features(comb, ann, SETTINGS[s][0], include_position=False, use_af=SETTINGS[s][1])
          for s in a.settings}
    am = pub_score("AlphaMissense", keys[te], ann_i); ok = np.isfinite(am)
    ref = pd.DataFrame([{"target": a.target, "reference": "AlphaMissense",
                         "auprc": average_precision_score(y[te][ok], am[ok]), "n_test": int(ok.sum()),
                         "prevalence": float(y[te].mean())}])
    ref.to_csv(f"{a.out}/{tag}_reference.csv", index=False)
    print(f"target {a.target} ({tgene}): test {len(te)} (prevalence {y[te].mean():.3f}); ClinVar base {len(base)}; "
          f"functional source pool {len(source)} from {others}", flush=True)
    sizes = sorted({0, *[n for n in a.sizes if n < len(source)], len(source), len(base)})
    rng = np.random.default_rng(a.seed)
    modes = ["plain", "upweight"] if a.upweight == "both" else ["upweight" if a.upweight == "yes" else "plain"]
    recs = []
    store = {}   # (mode, n, setting, model) -> list of test-set Platt predictions, one per repeat

    def run(mode, n, rep, tr):
        for s in a.settings:
            for m in a.models:
                P, _ = fit_predict(Xs[s], y, groups, tr, te, kind=m, inner_groups=genes, seed=rep,
                                   tune_models=not a.no_tune)
                mm = all_metrics(y[te], P["platt"])
                store.setdefault((mode, n, s, m), []).append(np.asarray(P["platt"], float))
                recs.append({"target": a.target, "mode": mode, "n_sge": n, "setting": s, "model": m, "rep": rep,
                             "n_train_rows": len(tr), **{q: mm[q] for q in ("auprc", "auroc", "brier", "ece")}})

    for n in sizes:
        n_rep = a.reps if n < len(source) else 1   # n = 0 (scheme A) also gets --reps training seeds
        for rep in range(n_rep):
            sub = stratified_subset(source, y, n, rng) if n > 0 else np.array([], dtype=int)
            if n == 0:
                run("plain", 0, rep, base)
                continue
            for mode in modes:
                k = max(int(round(len(base) / max(len(sub), 1))), 1) if mode == "upweight" and n < len(base) else 1
                run(mode, n, rep, np.concatenate([base] + [sub] * k))
            if not a.no_only:
                run("only", n, rep, sub)
        print(f"  n={n} done", flush=True)
    R = pd.DataFrame(recs); R.to_csv(f"{a.out}/{tag}_runs.csv", index=False)
    S = (R.groupby(["mode", "setting", "model", "n_sge"])
         .agg(auprc=("auprc", "mean"), auprc_sd=("auprc", "std"), auroc=("auroc", "mean"), brier=("brier", "mean"),
              brier_sd=("brier", "std"), ece=("ece", "mean"), reps=("rep", "nunique")).reset_index())
    S.to_csv(f"{a.out}/{tag}_summary.csv", index=False)

    # size-matched control: A (n=0) vs only(n=len(base)) vs plain(n=len(base))
    rows = []
    for (s, m), g in S.groupby(["setting", "model"]):
        pick = lambda mode, n: g[(g["mode"] == mode) & (g["n_sge"] == n)]
        for label, row in (("A: ClinVar only", pick("plain", 0)),
                           (f"only: {len(base)} functional labels, no ClinVar", pick("only", len(base))),
                           (f"plain: ClinVar + {len(base)} functional labels", pick("plain", len(base)))):
            if len(row):
                r = row.iloc[0]
                rows.append({"setting": s, "model": m, "training": label, "auprc": r["auprc"], "auprc_sd": r["auprc_sd"],
                             "brier": r["brier"], "ece": r["ece"], "reps": int(r["reps"])})
    M = pd.DataFrame(rows); M.to_csv(f"{a.out}/{tag}_size_matched.csv", index=False)

    # ---- paired, residue-clustered bootstrap on the same test variants (whole residues resampled) ----
    if a.n_boot > 0:
        Y = y[te]
        pos = comb["pos"].to_numpy()[te]
        members = {c: np.where(pos == c)[0] for c in pd.unique(pos)}
        uk = list(members)
        brng = np.random.default_rng(1)
        boots = [np.concatenate([members[uk[j]] for j in brng.integers(0, len(uk), len(uk))]) for _ in range(a.n_boot)]
        amv = pub_score("AlphaMissense", keys[te], ann_i)
        prev_t = float(Y.mean())
        lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))

        def metric(name, yy, pp):
            if name == "auprc":
                return average_precision_score(yy, pp) if len(np.unique(yy)) == 2 else np.nan
            return float(np.mean((pp - yy) ** 2)) if name == "brier" else ece(yy, pp)

        def diff(f1, f2, name, mask=None):
            k = max(len(f1), len(f2))
            f1 = f1 * k if len(f1) == 1 else f1
            f2 = f2 * k if len(f2) == 1 else f2

            def one(ix, r=None):
                ix = ix if mask is None else ix[mask[ix]]
                rr = range(k) if r is None else [r]
                return float(np.mean([metric(name, Y[ix], f1[q][ix]) - metric(name, Y[ix], f2[q][ix]) for q in rr]))
            allix = np.arange(len(Y))
            full = one(allix)
            per_seed = [one(allix, q) for q in range(k)]
            sd = float(np.std(per_seed)) if k > 1 else 0.0
            same = int(sum(np.sign(v) == np.sign(full) for v in per_seed))   # seeds whose difference has the pooled sign
            d = np.array([one(ix) for ix in boots]); d = d[np.isfinite(d)]
            return full, float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), float(np.mean(d < 0)), sd, same, k

        psizes = sorted({n for n in (a.paired_sizes or [100, len(base), 1600]) if n in sizes})
        prow = []
        for s in a.settings:
            for m in a.models:
                A = store.get(("plain", 0, s, m))
                if not A:
                    continue
                shift = lg(np.array(prev_t)) - lg(np.array(y[base].mean()))
                Ashift = [1 / (1 + np.exp(-(lg(p) + shift))) for p in A]
                okam = np.isfinite(amv)

                def add(cmp_, n, f1, f2, metrics, mask=None):
                    for mt in metrics:
                        d0, lo, hi, pn, sd, same, k = diff(f1, f2, mt, mask)
                        prow.append({"setting": s, "model": m, "n_sge": n, "comparison": cmp_, "metric": mt,
                                     "diff": d0, "lo": lo, "hi": hi, "frac_boot_negative": pn, "sd_repeats": sd,
                                     "seeds_same_sign": same, "n_seeds": k,
                                     "rule_met": bool((lo > 0 or hi < 0) and same == k),
                                     "n_test": int(len(Y) if mask is None else mask.sum())})
                for n in psizes:
                    for mode in ("only", "plain"):
                        F = store.get((mode, n, s, m))
                        if not F:
                            continue
                        add(f"{mode}(n={n}) - A", n, F, A, ("auprc", "brier", "ece"))
                        add(f"{mode}(n={n}) - A+prior_shift", n, F, Ashift, ("brier", "ece"))
                        add(f"{mode}(n={n}) - AlphaMissense", n, F, [amv], ("auprc",), okam)
                    Fo, Fp = store.get(("only", n, s, m)), store.get(("plain", n, s, m))
                    if Fo and Fp:
                        add(f"only(n={n}) - plain(n={n})", n, Fo, Fp, ("auprc", "brier", "ece"))
                add("A - AlphaMissense", 0, A, [amv], ("auprc",), okam)
                add("A+prior_shift - A", 0, Ashift, A, ("brier", "ece"))
        PD = pd.DataFrame(prow); PD.to_csv(f"{a.out}/{tag}_paired.csv", index=False)
        print("\n=== Paired differences (first minus second), residue-clustered bootstrap, "
              f"{a.n_boot} resamples; sd_repeats = spread across training redraws ===")
        print(PD.round(3).to_string(index=False))

    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print("\n=== AUPRC / Brier / ECE (Platt) vs number of functional labels n ===")
    print(S.round(3).to_string(index=False))
    print("\n=== AlphaMissense reference ===\n", ref.round(3).to_string(index=False))
    print(f"\n=== Size-matched control (same number of rows: {len(base)}) ===\n", M.round(3).to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing; skipped figure"); return
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    for ax, (col, lab_) in zip(axes, (("auprc", "AUPRC"), ("brier", "Brier score"))):
        for (s, mode, m), g in S.groupby(["setting", "mode", "model"]):
            g = g.sort_values("n_sge")
            if mode != "plain":
                g = g[g["n_sge"] > 0]
            ax.errorbar(g["n_sge"].clip(lower=1), g[col], yerr=g[f"{col}_sd"].fillna(0) if f"{col}_sd" in g else None,
                        marker="o", ms=3, lw=1.2, capsize=2, ls={"plain": "-", "upweight": "--", "only": ":"}[mode],
                        label=f"{s}, {m}, {mode}")
        if col == "auprc":
            ax.axhline(ref["auprc"].iloc[0], color="k", ls=":", lw=1.2, label="AlphaMissense")
            ax.axhline(ref["prevalence"].iloc[0], color="gray", ls=":", lw=0.8, label="no skill")
        ax.axvline(len(base), color="tab:red", lw=0.6, alpha=0.5, label=f"n = ClinVar base ({len(base)})")
        ax.set_xscale("log"); ax.set_xlabel("Functional labels from other genes (n)")
        ax.set_ylabel(lab_); ax.set_title(f"{a.target}", fontsize=9)
    axes[0].legend(fontsize=5.5, frameon=False, loc="lower right"); fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}/{tag}_fig.{ext}", dpi=300)
    print(f"\nWrote results to {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--annotations", default="data/annotations.csv")
    ap.add_argument("--sge", nargs="+", required=True, help="NAME=variants.csv,annotations.csv (one per functional set)")
    ap.add_argument("--target", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="results/label_curve")
    ap.add_argument("--models", default="lgbm", type=lambda s: s.split(","))
    ap.add_argument("--settings", nargs="+", default=["predictors"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[10, 25, 50, 100, 200, 400, 800, 1600, 3200])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--upweight", choices=["both", "yes", "no"], default="both")
    ap.add_argument("--no-only", action="store_true", help="skip the functional-only training sets")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--n-boot", type=int, default=500, help="paired bootstrap resamples (0 = skip)")
    ap.add_argument("--paired-sizes", nargs="+", type=int, default=None,
                    help="n values for the paired table (default: 100, len(ClinVar base), 1600)")
    main(ap.parse_args())
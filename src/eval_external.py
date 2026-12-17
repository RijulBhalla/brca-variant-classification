"""Gene-agnostic external test: train on ClinVar (other genes) with or without functional labels from other
genes' saturation-editing / mutational-scanning sets, and test on ONE target functional set.
Replaces eval_brca2.py for new targets (eval_brca2.py is unchanged, so earlier results stay reproducible).

Usage, target CHEK2 (CHK2 yeast map), sources BRCA1 and BRCA2 editing labels:
  python src/eval_external.py --labeled data/labeled.csv --annotations data/annotations.csv ^
      --sge findlay=data/findlay_variants.csv,data/annotations_findlay.csv ^
            brca2=data/brca2_variants.csv,data/annotations_brca2.csv ^
            chek2=data/chek2_variants.csv,data/annotations_chek2.csv ^
      --target chek2 --match-prevalence --out results/chek2
Repeat for BRCA2 as the target with  --target brca2  to check that this script reproduces eval_brca2.py (scheme
names differ: A_clinvar_other_genes, B_plus_<source>, B_plus_all; C_clinvar_incl_target with --with-c).

Training schemes (the target gene's own ClinVar labels are NEVER used except in scheme C):
  A_clinvar_other_genes   ClinVar labels of all genes except the target gene
  B_plus_<source>         A + the labels of one other functional set
  B_plus_all              A + the labels of every other functional set
  *_matched               (with --match-prevalence) the same, but the functional labels are subsampled so their
                          loss-of-function rate equals the TARGET's. Tests whether the gain from functional
                          labels is only the base rate.
  C_clinvar_incl_target   (with --with-c) all ClinVar labels minus variants in the target table
Calibration columns: raw / platt / isotonic as before, plus platt_prior_shift = platt with its logit shifted so
the mean prediction matches the TARGET's loss-of-function rate (an oracle base-rate-only correction, no labels).
Outputs (prefix = --tag, default the target name): <tag>_predictions.csv (same columns as b2_predictions.csv),
<tag>_summary.csv, <tag>_published.csv, <tag>_strata.csv, <tag>_vs_alphamissense.csv (per variant and collapsed to
one row per protein change), <tag>_recalibration.csv, <tag>_paired.csv.
<tag>_paired.csv: paired bootstrap differences (averaged over all repeats) with 95% intervals, resampling whole RESIDUES (--cluster pos; variants at
one residue are not independent). Comparisons: each B scheme minus A, each *_matched minus its unmatched B, each B minus
A-with-prior-shift (the label-free base-rate control), and A and each B minus AlphaMissense (AUPRC only). Differences are
of AUPRC, Brier and ECE (for Brier and ECE a NEGATIVE difference means the first system is better). Many comparisons are
made, so name one primary in advance (--primary-setting / --primary-model); the rest are exploratory."""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from evaluate import all_metrics, bootstrap_ci, ece
from modeling import KINDS, build_features, fit_predict, load_annotations
from research_v2 import PRED, SETTINGS, paired_boot, pub_score
from splits import region_groups

COLS = ["variant_key", "gene", "pos", "ref_aa", "alt_aa", "label"]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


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


def match_prevalence(idx, y, prev, rng):
    """Subsample idx so the share of y==1 equals prev (drops from whichever class is over-represented)."""
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    if len(pos) == 0 or len(neg) == 0:
        return idx
    if len(pos) / (len(pos) + len(neg)) > prev:
        pos = rng.choice(pos, size=max(1, int(round(prev / (1 - prev) * len(neg)))), replace=False)
    else:
        neg = rng.choice(neg, size=max(1, int(round(len(pos) * (1 - prev) / prev))), replace=False)
    return np.sort(np.concatenate([pos, neg]))


def main(a):
    os.makedirs(a.out, exist_ok=True)
    tag = a.tag or a.target
    sge = parse_sge(a.sge)
    if a.target not in sge:
        raise SystemExit(f"--target {a.target} must be one of the --sge names {list(sge)}")
    lab = pd.read_csv(a.labeled)[COLS]
    parts = [lab.assign(source="clinvar")]
    tdf = None
    for name, (vp, _) in sge.items():
        d = pd.read_csv(vp)
        parts.append(d[COLS].assign(source=name))
        if name == a.target:
            tdf = d
    comb = pd.concat(parts, ignore_index=True)
    ann = load_annotations([a.annotations] + [an for _, an in sge.values()])
    ann_i = ann.set_index("variant_key")
    y = comb["label"].to_numpy().astype(int)
    genes = comb["gene"].to_numpy()
    groups = region_groups(comb)
    src = comb["source"].to_numpy()
    keys = comb["variant_key"].to_numpy()
    te = np.where(src == a.target)[0]
    tgene = np.unique(genes[te])
    if len(tgene) != 1:
        raise SystemExit(f"target table has several genes {tgene}; expected one")
    tgene = tgene[0]
    tkeys = set(tdf["variant_key"])
    prev_t = float(y[te].mean())
    status = np.where(tdf["in_clinvar_labeled"].to_numpy() == 1, "ClinVar labeled",
                      np.where(tdf["in_clinvar_vus"].to_numpy() == 1, "ClinVar VUS", "not in ClinVar"))
    status = pd.Series(status, index=tdf["variant_key"]).reindex(keys[te]).to_numpy()
    print(f"Target {a.target} ({tgene}): {len(te)} variants, {int(y[te].sum())} loss of function, "
          f"prevalence {prev_t:.3f}; status {pd.Series(status).value_counts().to_dict()}")
    for name in sge:
        ix = np.where(src == name)[0]
        print(f"  source {name}: {len(ix)} variants, prevalence {y[ix].mean():.3f}")
    others = [n for n in sge if n != a.target]
    cv = src == "clinvar"
    A = np.where(cv & (genes != tgene) & ~np.isin(keys, list(tkeys)))[0]
    schemes = {"A_clinvar_other_genes": A}
    rng = np.random.default_rng(0)
    pools = {f"B_plus_{n}": np.where(src == n)[0] for n in others}
    if len(others) > 1:
        pools["B_plus_all"] = np.where(np.isin(src, others))[0]
    for sch, ix in pools.items():
        schemes[sch] = np.union1d(A, ix)
    if a.match_prevalence:
        for sch, ix in pools.items():
            m = match_prevalence(ix, y, prev_t, rng)
            schemes[sch + "_matched"] = np.union1d(A, m)
            print(f"  {sch}_matched: functional labels {len(ix)} -> {len(m)} (prevalence {y[m].mean():.3f})")
    if a.with_c:
        schemes["C_clinvar_incl_target"] = np.where(cv & ~np.isin(keys, list(tkeys)))[0]
    Xs = {s: build_features(comb, ann, SETTINGS[s][0], include_position=False, use_af=SETTINGS[s][1])
          for s in a.settings}
    recs = []
    for sch, tr in schemes.items():
        print(f"{sch}: {len(tr)} training variants ({int(y[tr].sum())} positive, prevalence {y[tr].mean():.3f})",
              flush=True)
        shift = logit(np.array(prev_t)) - logit(np.array(y[tr].mean()))
        for s in a.settings:
            for m in a.models:
                for rep in range(a.repeats):
                    P, _ = fit_predict(Xs[s], y, groups, tr, te, kind=m, inner_groups=genes, seed=rep,
                                       tune_models=not a.no_tune)
                    shifted = 1 / (1 + np.exp(-(logit(P["platt"]) + shift)))
                    recs.append(pd.DataFrame({"repeat": rep, "scheme": sch, "setting": s, "model": m,
                                              "n_train": len(tr), "variant_key": keys[te], "label": y[te],
                                              "status": status, **{f"p_{k}": P[k] for k in KINDS},
                                              "pshift_platt": shifted}))
    pred = pd.concat(recs, ignore_index=True)
    pred.to_csv(f"{a.out}/{tag}_predictions.csv", index=False)
    cfg = ["scheme", "setting", "model"]
    cals = {**{k: f"p_{k}" for k in KINDS}, "platt_prior_shift": "pshift_platt"}

    rows = []
    for keyc, g in pred.groupby(cfg):
        for subset in ("all", "not_in_clinvar_labeled"):
            gg = g if subset == "all" else g[g["status"] != "ClinVar labeled"]
            for cal, col in cals.items():
                per = [all_metrics(r["label"].to_numpy(), r[col].to_numpy()) for _, r in gg.groupby("repeat")]
                r0 = gg[gg["repeat"] == 0]
                lo, hi = (bootstrap_ci(r0["label"].to_numpy(), r0[col].to_numpy(), "auprc")
                          if cal == "platt" else (np.nan, np.nan))
                rows.append({**dict(zip(cfg, keyc)), "subset": subset, "calibration": cal, "n": len(r0),
                             "prevalence": float(r0["label"].mean()), "n_train": int(g["n_train"].mean()),
                             **{k: float(np.nanmean([d[k] for d in per])) for k in ("auprc", "auroc", "brier", "ece", "mcc")},
                             "auprc_lo": lo, "auprc_hi": hi})
    summ = pd.DataFrame(rows); summ.to_csv(f"{a.out}/{tag}_summary.csv", index=False)

    p0 = pred[(pred["repeat"] == 0) & (pred["scheme"] == "A_clinvar_other_genes") &
              (pred["setting"] == a.settings[0]) & (pred["model"] == a.models[0])]
    prow = []
    for subset in ("all", "not_in_clinvar_labeled"):
        g = p0 if subset == "all" else p0[p0["status"] != "ClinVar labeled"]
        for name in PRED:
            sc = pub_score(name, g["variant_key"].to_numpy(), ann_i)
            ok = np.isfinite(sc); yy = g["label"].to_numpy()[ok]
            if len(np.unique(yy)) < 2:
                continue
            r = pd.Series(sc[ok]).rank(pct=True).to_numpy()
            lo, hi = bootstrap_ci(yy, r, "auprc"); mm = all_metrics(yy, r)
            prow.append({"model": name, "subset": subset, "n": int(ok.sum()), "prevalence": float(yy.mean()),
                         "auprc": mm["auprc"], "auprc_lo": lo, "auprc_hi": hi, "auroc": mm["auroc"]})
    pub = pd.DataFrame(prow); pub.to_csv(f"{a.out}/{tag}_published.csv", index=False)

    srows = []
    for keyc, g in pred[pred["repeat"] == 0].groupby(cfg):
        for st, gs in g.groupby("status"):
            yy = gs["label"].to_numpy()
            r = {**dict(zip(cfg, keyc)), "status": st, "n": len(yy), "prevalence": float(yy.mean()),
                 "mean_p_platt": float(gs["p_platt"].mean())}
            if len(np.unique(yy)) == 2:
                r["auprc_ours"] = average_precision_score(yy, gs["p_platt"])
                for name in PRED:
                    sc = pub_score(name, gs["variant_key"].to_numpy(), ann_i); ok = np.isfinite(sc)
                    if ok.sum() and len(np.unique(yy[ok])) == 2:
                        r[f"auprc_{name}"] = average_precision_score(yy[ok], sc[ok])
            srows.append(r)
    strata = pd.DataFrame(srows); strata.to_csv(f"{a.out}/{tag}_strata.csv", index=False)

    # paired comparison with AlphaMissense: per variant and collapsed to one row per protein change
    pc = (tdf.assign(pc=tdf["pos"].astype(str) + tdf["ref_aa"] + tdf["alt_aa"])
          .drop_duplicates("variant_key").set_index("variant_key")["pc"])
    vrows = []
    for keyc, g in pred[pred["repeat"] == 0].groupby(cfg):
        sc = pub_score("AlphaMissense", g["variant_key"].to_numpy(), ann_i); ok = np.isfinite(sc)
        d = pd.DataFrame({"y": g["label"].to_numpy()[ok], "p": g["p_platt"].to_numpy()[ok], "s": sc[ok],
                          "pc": pc.reindex(g["variant_key"].to_numpy()[ok]).to_numpy()})
        for collapsed in (False, True):
            dd = d.groupby("pc", as_index=False).mean() if collapsed else d
            yy = dd["y"].to_numpy().round().astype(int)
            if len(np.unique(yy)) < 2:
                continue
            lo, hi, pw = paired_boot(yy, dd["p"].to_numpy(), dd["s"].to_numpy())
            vrows.append({**dict(zip(cfg, keyc)), "collapsed": collapsed, "n": len(dd),
                          "auprc_ours": average_precision_score(yy, dd["p"]),
                          "auprc_alphamissense": average_precision_score(yy, dd["s"]),
                          "diff_lo": lo, "diff_hi": hi})
    vs = pd.DataFrame(vrows); vs["diff"] = vs["auprc_ours"] - vs["auprc_alphamissense"]
    vs.to_csv(f"{a.out}/{tag}_vs_alphamissense.csv", index=False)

    # paired, residue-clustered bootstrap differences between systems
    tinfo = tdf.drop_duplicates("variant_key").set_index("variant_key")
    clus = {"pos": tinfo["pos"], "protein": tinfo["pos"].astype(str) + tinfo["ref_aa"] + tinfo["alt_aa"]}.get(a.cluster)
    kk = keys[te]
    cl = (clus.reindex(kk).to_numpy() if clus is not None else np.arange(len(kk)))
    members = {c: np.where(cl == c)[0] for c in pd.unique(cl)}
    ukeys = list(members)
    brng = np.random.default_rng(1)
    boots = [np.concatenate([members[ukeys[j]] for j in brng.integers(0, len(ukeys), len(ukeys))])
             for _ in range(a.n_boot)]
    am = pub_score("AlphaMissense", kk, ann_i)
    Y = y[te]

    def metric(name, yy, pp):
        if name == "auprc":
            return average_precision_score(yy, pp) if len(np.unique(yy)) == 2 else np.nan
        return float(np.mean((pp - yy) ** 2)) if name == "brier" else ece(yy, pp)

    def diff(f1, f2, name, mask=None):
        """f1, f2: lists with one prediction array per repeat (or a single array, e.g. AlphaMissense). The metric
        difference is averaged over repeats inside every bootstrap resample; sd_repeats is its spread across repeats."""
        n_rep = max(len(f1) if isinstance(f1, list) else 1, len(f2) if isinstance(f2, list) else 1)
        f1 = f1 if isinstance(f1, list) else [f1] * n_rep
        f2 = f2 if isinstance(f2, list) else [f2] * n_rep

        def one(ix, r=None):
            ix = ix if mask is None else ix[mask[ix]]
            rr = range(n_rep) if r is None else [r]
            return float(np.mean([metric(name, Y[ix], f1[k][ix]) - metric(name, Y[ix], f2[k][ix]) for k in rr]))
        allix = np.arange(len(Y))
        full = one(allix)
        sd = float(np.std([one(allix, k) for k in range(n_rep)])) if n_rep > 1 else 0.0
        d = np.array([one(ix) for ix in boots]); d = d[np.isfinite(d)]
        return full, float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), float(np.mean(d < 0)), sd

    A_NAME = "A_clinvar_other_genes"
    prow2 = []
    for (s_, m_), gg in pred.groupby(["setting", "model"]):
        P = {sch: {rp: g_.set_index("variant_key").reindex(kk) for rp, g_ in gs.groupby("repeat")}
             for sch, gs in gg.groupby("scheme")}
        P = {sch: {"p": [d_["p_platt"].to_numpy() for _, d_ in sorted(v.items())],
                   "shift": [d_["pshift_platt"].to_numpy() for _, d_ in sorted(v.items())]} for sch, v in P.items()}
        if A_NAME not in P:
            continue
        pa, pa_shift = P[A_NAME]["p"], P[A_NAME]["shift"]
        okam = np.isfinite(am)

        def add(cmp_, first, second, metrics, mask=None):
            for mt in metrics:
                d0, lo, hi, pneg, sd = diff(first, second, mt, mask)
                prow2.append({"setting": s_, "model": m_, "comparison": cmp_, "metric": mt, "diff": d0,
                              "lo": lo, "hi": hi, "frac_boot_negative": pneg, "sd_repeats": sd,
                              "n": int(len(Y) if mask is None else mask.sum())})

        for sch in P:
            if sch == A_NAME or sch.startswith("C_"):
                continue
            ps = P[sch]["p"]
            if sch.endswith("_matched"):
                base = sch[:-len("_matched")]
                if base in P:
                    add(f"{sch} - {base}", ps, P[base]["p"], ("auprc", "brier", "ece"))
            else:
                add(f"{sch} - {A_NAME}", ps, pa, ("auprc", "brier", "ece"))
                add(f"{sch} - {A_NAME}+prior_shift", ps, pa_shift, ("brier", "ece"))
        for sch in P:
            if not sch.startswith("C_"):
                add(f"{sch} - AlphaMissense", P[sch]["p"], am, ("auprc",), okam)
        add(f"{A_NAME}+prior_shift - {A_NAME}", pa_shift, pa, ("brier", "ece"))
    paired = pd.DataFrame(prow2); paired.to_csv(f"{a.out}/{tag}_paired.csv", index=False)

    # recalibration with n local target labels (Platt map only), blocks of 10 residues
    rng = np.random.default_rng(0)
    pos_t = tdf.drop_duplicates("variant_key").set_index("variant_key")["pos"]
    rrows = []
    for keyc, g in pred[pred["repeat"] == 0].groupby(cfg):
        yy, z = g["label"].to_numpy(int), logit(g["p_platt"].to_numpy())
        block = pos_t.reindex(g["variant_key"]).to_numpy(int) // 10
        ub = np.unique(block)
        base = all_metrics(yy, g["p_platt"].to_numpy())
        rrows.append({**dict(zip(cfg, keyc)), "n_cal": 0, "ece": base["ece"], "brier": base["brier"], "reps_used": 1})
        for n in a.sizes:
            e, b = [], []
            for _ in range(a.recal_reps):
                cal = np.zeros(len(yy), bool)
                for blk in rng.permutation(ub):
                    cal |= block == blk
                    if cal.sum() >= n:
                        break
                tt = ~cal
                if len(np.unique(yy[cal])) < 2 or len(np.unique(yy[tt])) < 2 or tt.sum() < 50:
                    continue
                lr = LogisticRegression(C=1e6, max_iter=1000).fit(z[cal].reshape(-1, 1), yy[cal])
                m = all_metrics(yy[tt], lr.predict_proba(z[tt].reshape(-1, 1))[:, 1])
                e.append(m["ece"]); b.append(m["brier"])
            if e:
                rrows.append({**dict(zip(cfg, keyc)), "n_cal": n, "ece": np.mean(e), "brier": np.mean(b), "reps_used": len(e)})
        rrows.append({**dict(zip(cfg, keyc)), "n_cal": -1, "ece": np.nan, "brier": yy.mean() * (1 - yy.mean()), "reps_used": 0})
    rec = pd.DataFrame(rrows); rec.to_csv(f"{a.out}/{tag}_recalibration.csv", index=False)

    pd.set_option("display.width", 250)
    show = summ[(summ["calibration"].isin(["platt", "platt_prior_shift"])) & (summ["subset"] == "all")]
    show = show[(show["calibration"] == "platt") | (show["scheme"] == "A_clinvar_other_genes")]
    print(f"\n=== {a.target}: AUPRC / Brier / ECE, all variants (platt; platt_prior_shift shown for scheme A only) ===")
    print(show[cfg + ["calibration", "n_train", "prevalence", "auprc", "auprc_lo", "auprc_hi", "auroc", "brier", "ece"]]
          .round(3).to_string(index=False))
    print("\n=== Published, same variants ===\n", pub.round(3).to_string(index=False))
    print("\n=== Ours minus AlphaMissense (paired bootstrap 95% CI, repeat 0; collapsed = one row per protein change) ===\n",
          vs[cfg + ["collapsed", "n", "auprc_ours", "auprc_alphamissense", "diff", "diff_lo", "diff_hi"]]
          .round(3).to_string(index=False))
    prim = paired[(paired["setting"] == a.primary_setting) & (paired["model"] == a.primary_model)]
    print(f"\n=== PRIMARY comparisons ({a.primary_setting}, {a.primary_model}); paired bootstrap over {a.cluster} clusters, all repeats, "
          f"{a.n_boot} resamples; other settings/models are exploratory (see {tag}_paired.csv) ===")
    print("(each difference is averaged over the repeats; sd_repeats = spread of the point estimate across repeats)")
    print(prim[["comparison", "metric", "n", "diff", "lo", "hi", "sd_repeats"]].round(3).to_string(index=False))
    print(f"\nWrote results to {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--annotations", default="data/annotations.csv")
    ap.add_argument("--sge", nargs="+", required=True, help="NAME=variants.csv,annotations.csv (one per functional set)")
    ap.add_argument("--target", required=True, help="the NAME to test on; the others are label sources")
    ap.add_argument("--tag", default=None, help="output file prefix (default: the target name)")
    ap.add_argument("--out", default="results/external")
    ap.add_argument("--match-prevalence", action="store_true")
    ap.add_argument("--with-c", action="store_true", help="also run scheme C (ClinVar including the target gene)")
    ap.add_argument("--models", default="lr,lgbm", type=lambda s: s.split(","))
    ap.add_argument("--settings", default="independent,independent_noaf,predictors", type=lambda s: s.split(","))
    ap.add_argument("--sizes", default="10,25,50,100,200,400", type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--recal-reps", type=int, default=100)
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--n-boot", type=int, default=500, help="bootstrap resamples for the paired comparisons")
    ap.add_argument("--cluster", choices=["pos", "protein", "none"], default="pos",
                    help="resample whole residues (pos), protein changes, or single variants (none)")
    ap.add_argument("--primary-setting", default="predictors")
    ap.add_argument("--primary-model", default="lgbm")
    main(ap.parse_args())
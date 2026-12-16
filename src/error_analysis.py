"""Error analysis on the external (saturation-editing) test sets: WHERE and on WHICH substitutions does the model fail?

Usage:
  python src/error_analysis.py --preds results/brca2/b2_predictions.csv results/reverse/rv_predictions.csv ^
      --names BRCA2 BRCA1 ^
      --variants data/brca2_variants.csv data/findlay_variants.csv ^
      --annotations data/annotations.csv data/annotations_findlay.csv data/annotations_brca2.csv ^
      --out results/errors --model lgbm --setting predictors --schemes A B

Inputs: the prediction files from eval_brca2.py / eval_reverse.py (--names and --variants in the same order as
--preds; the variants tables supply protein position and amino acids). --schemes picks training schemes by the
letter before the first underscore (A = ClinVar from other genes, B = + other gene's functional labels, ...).

Per training scheme the script reports, for each protein region and each substitution class:
  n, loss-of-function prevalence, AUROC and AUPRC of the model (probabilities averaged over repeats) and of
  AlphaMissense, false-positive and false-negative counts at 0.5, and mean predicted vs observed rate.
Regions: fixed-width position bins (default 100 residues) and, where defined, named domains (DOMAINS below; the
boundaries are approximate -- check them against UniProt before quoting them, or pass --domains-file with columns
gene,name,start,end). Metrics are reported only where a region has at least --min-n variants and --min-pos of each
class; other regions are listed with n and prevalence only.
Outputs: ea_regions.csv, ea_domains.csv, ea_substitutions.csv, ea_top_errors.csv, fig_errors_<gene>.png/.pdf,
ea_summary.txt."""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from modeling import load_annotations
from research_v2 import pub_score

THREE = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H",
         "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
         "Tyr": "Y", "Val": "V"}
CLASS = {**{a: "aliphatic" for a in "AVLIM"}, **{a: "aromatic" for a in "FWY"}, **{a: "polar" for a in "STNQ"},
         **{a: "positive" for a in "KRH"}, **{a: "negative" for a in "DE"}, "G": "glycine", "P": "proline",
         "C": "cysteine"}
# APPROXIMATE boundaries (residues); verify against UniProt before quoting.
DOMAINS = [("BRCA1", "RING / N-terminus", 1, 109), ("BRCA1", "BRCT repeats", 1646, 1863),
           ("BRCA2", "DNA-binding domain", 2479, 3190)]


def aa1(x):
    x = str(x)
    return THREE.get(x[:1].upper() + x[1:3].lower(), x[:1].upper()) if len(x) == 3 else x.upper()


def metrics(y, p, s):
    out = {"n": len(y), "prevalence": float(np.mean(y)) if len(y) else np.nan}
    ok = len(np.unique(y)) == 2
    out["auroc"] = roc_auc_score(y, p) if ok else np.nan
    out["auprc"] = average_precision_score(y, p) if ok else np.nan
    out["am_auroc"] = roc_auc_score(y[np.isfinite(s)], s[np.isfinite(s)]) if ok and np.isfinite(s).sum() > 5 and \
        len(np.unique(y[np.isfinite(s)])) == 2 else np.nan
    out["am_auprc"] = average_precision_score(y[np.isfinite(s)], s[np.isfinite(s)]) if not np.isnan(out["am_auroc"]) else np.nan
    pred = (p >= 0.5).astype(int)
    out.update({"fp": int(((pred == 1) & (y == 0)).sum()), "fn": int(((pred == 0) & (y == 1)).sum()),
                "mean_pred": float(np.mean(p)) if len(y) else np.nan})
    return out


def table(df, by, a):
    rows = []
    for key, g in df.groupby(by, observed=True):
        y = g["label"].to_numpy().astype(int)
        r = metrics(y, g["p"].to_numpy(), g["am"].to_numpy())
        if r["n"] < a.min_n or min(y.sum(), len(y) - y.sum()) < a.min_pos:
            r.update({k: np.nan for k in ("auroc", "auprc", "am_auroc", "am_auprc")})
        rows.append({by: key, **r})
    return pd.DataFrame(rows)


def main(a):
    os.makedirs(a.out, exist_ok=True)
    ann = load_annotations(a.annotations).set_index("variant_key")
    doms = DOMAINS if not a.domains_file else [tuple(r) for r in pd.read_csv(a.domains_file)[
        ["gene", "name", "start", "end"]].itertuples(index=False)]
    reg, dom, sub, errs, lines = [], [], [], [], []
    for path, gene, vpath in zip(a.preds, a.names, a.variants):
        d = pd.read_csv(path)
        v = pd.read_csv(vpath)[["variant_key", "pos", "ref_aa", "alt_aa"]].drop_duplicates("variant_key")
        d = d[(d["model"] == a.model) & (d["setting"] == a.setting)]
        for sch, g in d.groupby("scheme"):
            if sch.split("_")[0] not in a.schemes:
                continue
            m = g.groupby("variant_key").agg(label=("label", "first"), p=(f"p_{a.cal}", "mean")).reset_index()
            m = m.merge(v, on="variant_key", how="left")
            m["am"] = pub_score("AlphaMissense", m["variant_key"].to_numpy(), ann)
            m["am"] = m["am"].to_numpy(float)
            pk = m["pos"].astype(str) + m["ref_aa"].astype(str) + m["alt_aa"].astype(str)
            conflict = int((m.groupby(pk)["label"].nunique() > 1).sum())
            msg = (f"{gene} {sch}: {len(m)} variants, {pk.nunique()} unique protein changes "
                   f"({len(m) - pk.nunique()} extra nucleotide variants), {conflict} protein changes with conflicting labels")
            lines.append(msg); print(msg)
            if a.collapse:   # one row per protein change: mean probability / AlphaMissense, majority label
                m["_k"] = pk
                m = m.groupby("_k", as_index=False).agg(variant_key=("variant_key", "first"), label=("label", "mean"),
                                                        p=("p", "mean"), pos=("pos", "first"), ref_aa=("ref_aa", "first"),
                                                        alt_aa=("alt_aa", "first"), am=("am", "mean"))
                m["label"] = (m["label"] >= 0.5).astype(int)
            m["ref1"], m["alt1"] = m["ref_aa"].map(aa1), m["alt_aa"].map(aa1)
            m["bin"] = (m["pos"] // a.bin) * a.bin
            m["region"] = m["bin"].astype(int).astype(str) + "-" + (m["bin"] + a.bin - 1).astype(int).astype(str)
            m["alt_class"] = m["alt1"].map(CLASS).fillna("other")
            m["flag"] = np.select([m["alt1"] == "P", m["ref1"] == "G", m["ref1"] == "C", m["alt1"] == "C"],
                                  ["to proline", "from glycine", "from cysteine", "to cysteine"], "other")
            m["change"] = np.where(m["ref1"].map(CLASS) == m["alt1"].map(CLASS), "same class", "class change")
            for name, col in (("region", "bin"), ("alt_class", "alt_class"), ("flag", "flag"), ("change", "change")):
                t = table(m, col, a)
                t.insert(0, "scheme", sch); t.insert(0, "test_gene", gene)
                (reg if name == "region" else sub).append(t.assign(kind=name) if name != "region" else t)
            for gn, nm, s0, e0 in doms:
                if gn != gene:
                    continue
                gg = m[(m["pos"] >= s0) & (m["pos"] <= e0)]
                y = gg["label"].to_numpy().astype(int)
                dom.append({"test_gene": gene, "scheme": sch, "domain": f"{nm} ({s0}-{e0})",
                            **metrics(y, gg["p"].to_numpy(), gg["am"].to_numpy())})
            e = m[((m["p"] >= 0.5) & (m["label"] == 0)) | ((m["p"] < 0.5) & (m["label"] == 1))].copy()
            e["error"] = np.where(e["label"] == 0, "false positive", "false negative")
            e["confidence"] = (e["p"] - 0.5).abs()
            e = e.sort_values("confidence", ascending=False).head(a.top)
            e.insert(0, "scheme", sch); e.insert(0, "test_gene", gene)
            errs.append(e[["test_gene", "scheme", "error", "variant_key", "pos", "ref_aa", "alt_aa", "p", "am", "label"]])
    R = pd.concat(reg, ignore_index=True); R.to_csv(f"{a.out}/ea_regions.csv", index=False)
    S = pd.concat(sub, ignore_index=True); S.to_csv(f"{a.out}/ea_substitutions.csv", index=False)
    D = pd.DataFrame(dom); D.to_csv(f"{a.out}/ea_domains.csv", index=False)
    E = pd.concat(errs, ignore_index=True); E.to_csv(f"{a.out}/ea_top_errors.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    cols = ["n", "prevalence", "auroc", "auprc", "am_auroc", "am_auprc", "fp", "fn", "mean_pred"]
    for gene in a.names:
        s = f"\n=== {gene}: by {a.bin}-residue region ({a.model}, {a.setting}) ===\n" + \
            R[R["test_gene"] == gene][["scheme", "bin"] + cols].round(3).to_string(index=False)
        lines.append(s); print(s)
        if len(D[D["test_gene"] == gene]):
            s = f"\n=== {gene}: named domains (approximate boundaries) ===\n" + \
                D[D["test_gene"] == gene][["scheme", "domain"] + cols].round(3).to_string(index=False)
            lines.append(s); print(s)
        for kind, col in (("flag", "flag"), ("alt_class", "alt_class"), ("change", "change")):
            t = S[(S["test_gene"] == gene) & (S["kind"] == kind)]
            s = f"\n=== {gene}: by {kind} ===\n" + t[["scheme", col] + cols].round(3).to_string(index=False)
            lines.append(s); print(s)
        t = E[E["test_gene"] == gene].head(2 * a.top)
        s = f"\n=== {gene}: most confident errors ===\n" + t.round(3).to_string(index=False)
        lines.append(s); print(s)
    open(f"{a.out}/ea_summary.txt", "w").write("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing; skipped figures"); return
    for gene in a.names:
        g = R[(R["test_gene"] == gene)]
        schemes = sorted(g["scheme"].unique())
        fig, ax = plt.subplots(figsize=(6.2, 3.2))
        bins = sorted(g["bin"].unique()); x = np.arange(len(bins)); w = 0.8 / (len(schemes) + 1)
        for i, sch in enumerate(schemes):
            gs = g[g["scheme"] == sch].set_index("bin").reindex(bins)
            ax.bar(x + i * w, gs["auroc"], w, label=sch.replace("_", " "))
        gs = g[g["scheme"] == schemes[0]].set_index("bin").reindex(bins)
        ax.bar(x + len(schemes) * w, gs["am_auroc"], w, color="k", alpha=0.6, label="AlphaMissense")
        ax2 = ax.twinx(); ax2.plot(x + 0.4, gs["prevalence"], "r.-", lw=1, label="prevalence")
        ax2.set_ylim(0, 1); ax2.set_ylabel("LOF prevalence", color="r", fontsize=8)
        ax.axhline(0.5, color="gray", lw=0.8, ls=":")
        ax.set_xticks(x + 0.4); ax.set_xticklabels([f"{int(b)}" for b in bins], rotation=60, fontsize=6)
        ax.set_ylim(0.3, 1.0); ax.set_xlabel("Residue (start of bin)"); ax.set_ylabel("AUROC")
        ax.set_title(f"{gene}: AUROC by region ({a.model}, {a.setting})", fontsize=9)
        ax.legend(fontsize=6, frameon=False, loc="lower left"); fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{a.out}/fig_errors_{gene}.{ext}", dpi=300)
        plt.close(fig)
    print(f"\nWrote results to {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--annotations", nargs="+", required=True)
    ap.add_argument("--out", default="results/errors")
    ap.add_argument("--model", default="lgbm")
    ap.add_argument("--setting", default="predictors")
    ap.add_argument("--schemes", nargs="+", default=["A", "B"])
    ap.add_argument("--cal", default="platt", choices=["raw", "platt", "isotonic"])
    ap.add_argument("--bin", type=int, default=100)
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--min-pos", type=int, default=8)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--domains-file", default=None)
    ap.add_argument("--collapse", action="store_true",
                    help="collapse nucleotide variants with the same protein change to one row")
    a = ap.parse_args()
    assert len(a.preds) == len(a.names) == len(a.variants), "--preds, --names and --variants must align"
    main(a)
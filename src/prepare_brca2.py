"""Prepare the Huang et al. BRCA2 DNA-binding-domain saturation genome editing (SGE) data as a second
external test set (a gene the model never sees).

Input: the supplementary workbook (Table S3: 'MAVE functional scores and functional categories of
6959 BRCA2 DBD SNVs'; GRCh38 coordinates are given, so no liftover is needed).

  python src/prepare_brca2.py --huang data/raw/41586_2024_8388_MOESM3_ESM.xlsx --labeled data/labeled.csv ^
      --vus data/vus.csv --out-dir data [--labels all|strong]
Then annotate with the existing scripts (same private dbNSFP link as before):
  python src/fetch_dbnsfp.py --url "%DBNSFP_URL%" --tbi data/raw/dbNSFP5.4a_grch38.gz.tbi ^
      --variants data/brca2_variants.csv --out data/dbnsfp_brca2_raw.tsv
  python src/prepare_annotations.py --raw data/dbnsfp_brca2_raw.tsv --variants data/brca2_variants.csv ^
      --out data/annotations_brca2.csv

Labels (missense SNVs only; the model never sees the functional scores):
  --labels all    : functional category P strong / P moderate / P supporting -> 1,
                    B strong / B moderate / B supporting -> 0              (default)
  --labels strong : P strong -> 1, B strong -> 0 (drops the weaker calls)
  VUS (intermediate) and variants with no category are dropped in both cases.
Output columns: variant_key (chrom:pos:ref:alt, GRCh38), gene, pos, ref_aa, alt_aa, label,
  in_clinvar_labeled, in_clinvar_vus, category, subdomain, mave_score"""

import argparse
import os

import pandas as pd

ONE2THREE = dict(A="Ala", R="Arg", N="Asn", D="Asp", C="Cys", Q="Gln", E="Glu", G="Gly", H="His",
                 I="Ile", L="Leu", K="Lys", M="Met", F="Phe", P="Pro", S="Ser", T="Thr", W="Trp",
                 Y="Tyr", V="Val")


def main(a):
    os.makedirs(a.out_dir, exist_ok=True)
    d = pd.read_excel(a.huang, sheet_name="Table S3", header=1)
    d.columns = [str(c).strip() for c in d.columns]
    need = ["Chrom", "REF", "ALT", "GRCh38Location", "EventType", "Amino acid change (p.)",
            "Functional category", "Model based functional score", "Subdomain"]
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise SystemExit(f"Table S3 lacks expected columns {miss}; found {list(d.columns)}")
    n0 = len(d)
    d = d[d["EventType"].astype(str).str.lower() == "missense"].copy()
    p = d["Amino acid change (p.)"].astype(str).str.extract(r"^([A-Z])(\d+)([A-Z])$")
    ok = p.notna().all(axis=1) & p[0].isin(ONE2THREE) & p[2].isin(ONE2THREE)
    print(f"{n0} rows; {len(d)} missense; {int(ok.sum())} with a parseable protein change")
    d, p = d[ok], p[ok]
    out = pd.DataFrame({
        "variant_key": d["Chrom"].astype(str).str.replace("chr", "", regex=False) + ":" +
                       d["GRCh38Location"].astype(int).astype(str) + ":" + d["REF"] + ":" + d["ALT"],
        "gene": "BRCA2", "pos": p[1].astype(int), "ref_aa": p[0].map(ONE2THREE), "alt_aa": p[2].map(ONE2THREE),
        "category": d["Functional category"].astype(str).str.strip(),
        "subdomain": d["Subdomain"], "mave_score": d["Model based functional score"]})
    pos_cat = ["P strong"] if a.labels == "strong" else ["P strong", "P moderate", "P supporting"]
    neg_cat = ["B strong"] if a.labels == "strong" else ["B strong", "B moderate", "B supporting"]
    print("categories among missense:\n", out["category"].value_counts().to_string())
    out["label"] = out["category"].map({**{c: 1 for c in pos_cat}, **{c: 0 for c in neg_cat}})
    out = out.dropna(subset=["label"]).copy()
    out["label"] = out["label"].astype(int)
    n_dup = out["variant_key"].duplicated().sum()
    out = out.drop_duplicates("variant_key")
    lab = set(pd.read_csv(a.labeled, usecols=["variant_key"])["variant_key"])
    vus = set(pd.read_csv(a.vus, usecols=["variant_key"])["variant_key"])
    out["in_clinvar_labeled"] = out["variant_key"].isin(lab).astype(int)
    out["in_clinvar_vus"] = out["variant_key"].isin(vus).astype(int)
    cols = ["variant_key", "gene", "pos", "ref_aa", "alt_aa", "label", "in_clinvar_labeled",
            "in_clinvar_vus", "category", "subdomain", "mave_score"]
    out[cols].to_csv(f"{a.out_dir}/brca2_variants.csv", index=False)
    print(f"\nkept {len(out)} variants ({int(out['label'].sum())} loss-of-function, prevalence {out['label'].mean():.3f}); "
          f"{n_dup} duplicate keys dropped")
    print(f"ClinVar high-review labeled: {int(out['in_clinvar_labeled'].sum())}; ClinVar VUS: {int(out['in_clinvar_vus'].sum())}")
    ov = out[out["in_clinvar_labeled"] == 1]
    if len(ov):
        cl = pd.read_csv(a.labeled).set_index("variant_key")["label"]
        agree = (ov.set_index("variant_key")["label"] == cl.reindex(ov["variant_key"])).mean()
        print(f"agreement between MAVE label and ClinVar label on the overlap: {agree:.3f} (n={len(ov)})")
    print(f"Wrote {a.out_dir}/brca2_variants.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--huang", required=True)
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--vus", required=True)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--labels", choices=["all", "strong"], default="all")
    main(ap.parse_args())
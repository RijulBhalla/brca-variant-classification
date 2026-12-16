"""Turn the raw dbNSFP rows fetched for extra score columns into data/annotations_extra.csv (one row per variant).

Step 1 (fetch; same tool you already use, only the --cols differ):
  python src/fetch_dbnsfp.py --url "https://dist.genos.us/academic/c88d62/dbNSFP5.4a_grch38.gz" --tbi data/raw/dbNSFP5.4a_grch38.gz.tbi ^
      --variants data/labeled.csv data/findlay_variants.csv data/brca2_variants.csv ^
      --cols "aaref,aaalt,aapos,genename,Ensembl_transcriptid,GPN_MSA_score,popEVE_score,MutFormer_score,PrimateAI_score,LIST-S2_score,SIFT4G_score,PROVEAN_score,MutationAssessor_score,MetaRNN_score,ClinPred_score,BayesDel_noAF_score,CADD_phred,MutPred2_score,DEOGEN2_score,gMVP_score,Polyphen2_HVAR_score,M-CAP_score,VEST4_score" ^
      --out data/dbnsfp_extra_raw.tsv
Step 2:
  python src/add_extra_scores.py --raw data/dbnsfp_extra_raw.tsv --variants data/labeled.csv data/findlay_variants.csv ^
      data/brca2_variants.csv --out data/annotations_extra.csv

dbNSFP stores one value per transcript, separated by ';'. For each variant we take the value belonging to the
transcript whose amino-acid change (reference, alternate, position) matches the variant's own protein change;
if none matches we take the first listed value and mark the row (transcript_matched = 0)."""
import argparse
import csv
import re

import numpy as np
import pandas as pd

ONE = dict(Ala="A", Arg="R", Asn="N", Asp="D", Cys="C", Gln="Q", Glu="E", Gly="G", His="H", Ile="I", Leu="L",
           Lys="K", Met="M", Phe="F", Pro="P", Ser="S", Thr="T", Trp="W", Tyr="Y", Val="V")
META = ["variant_key", "aaref", "aaalt", "aapos", "genename", "Ensembl_transcriptid"]
MISSING = {"", ".", "nan", "NA", "-"}


def parts(v):
    return [p.strip() for p in str(v).split(";")]


def to_float(s):
    if s in MISSING:
        return np.nan
    try:
        return float(s.split(",")[0])
    except ValueError:
        return np.nan


def main(a):
    v = pd.concat([pd.read_csv(f, usecols=["variant_key", "gene", "pos", "ref_aa", "alt_aa"]) for f in a.variants]
                  ).drop_duplicates("variant_key").set_index("variant_key")
    rows = {}
    with open(a.raw, newline="") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        extra = [c for c in rd.fieldnames if c not in META]
        for r in rd:
            rows.setdefault(r["variant_key"], []).append(r)
    out = []
    for key, rs in rows.items():
        if key not in v.index:
            continue
        ref1, alt1, pos = ONE.get(v.at[key, "ref_aa"]), ONE.get(v.at[key, "alt_aa"]), str(int(v.at[key, "pos"]))
        chosen, matched = None, 0
        for r in rs:
            ar, aa, ap = parts(r["aaref"]), parts(r["aaalt"]), parts(r["aapos"])
            n = len(ar)
            for i in range(n):
                if ar[i] == ref1 and i < len(aa) and aa[i] == alt1 and i < len(ap) and ap[i] == pos:
                    chosen, matched = (r, i, n), 1
                    break
            if matched:
                break
        if chosen is None:
            r = rs[0]; chosen = (r, 0, len(parts(r["aaref"])))
        r, i, n = chosen
        rec = {"variant_key": key, "transcript_matched": matched}
        for c in extra:
            p = parts(r[c])
            if len(p) == n:
                val = to_float(p[i])
            else:
                val = next((x for x in (to_float(q) for q in p) if not np.isnan(x)), np.nan)
            rec[c] = val
        out.append(rec)
    df = pd.DataFrame(out)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} of {len(v)} variants have a dbNSFP row; transcript matched for {int(df['transcript_matched'].sum())}")
    cov = df[extra].notna().mean().sort_values()
    print("coverage (fraction of variants with a value):")
    print(cov.round(3).to_string())
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--out", default="data/annotations_extra.csv")
    main(ap.parse_args())
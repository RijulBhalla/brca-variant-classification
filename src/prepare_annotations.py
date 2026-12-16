"""Step 2b: turn dbnsfp_raw.tsv (from fetch_dbnsfp.py) into ONE clean annotation row per variant.

dbNSFP stores transcript-specific values as ';'-separated lists. This script picks, for each
variant, the transcript whose protein change agrees with ClinVar's (gene, position, ref/alt amino
acid), preferring MANE and Ensembl-canonical transcripts, and reads the per-transcript predictor
scores from that transcript. Conservation and frequency values are position-level.

Usage:
    python src/prepare_annotations.py --raw dbnsfp_raw.tsv --variants data/labeled.csv data/vus.csv ^
        --out data/annotations.csv

Output columns: variant_key, in_dbnsfp, tx_matched, chosen_transcript, n_raw_rows,
  conservation (phyloP*, phastCons*, GERP*), frequency (af_*, af_observed),
  published predictors (REVEL_score, AlphaMissense_score, ESM1b_score).
Variants absent from dbNSFP get in_dbnsfp=0 and empty values. Allele frequencies missing for a
variant that IS in dbNSFP mean 'not observed' and become 0 (with af_observed=0).
"""

import argparse

import numpy as np
import pandas as pd

from fetch_dbnsfp import CONSERVATION_COLS, FREQUENCY_COLS, PREDICTOR_COLS

AA1 = dict(Ala="A", Arg="R", Asn="N", Asp="D", Cys="C", Gln="Q", Glu="E", Gly="G", His="H", Ile="I",
           Leu="L", Lys="K", Met="M", Phe="F", Pro="P", Ser="S", Thr="T", Trp="W", Tyr="Y", Val="V")
AF_RENAME = {"gnomAD4.1_joint_AF": "af_gnomad", "gnomAD4.1_joint_POPMAX_AF": "af_gnomad_popmax",
             "dbNSFP_POPMAX_AF": "af_dbnsfp_popmax"}


class Counter:
    ambiguous = 0


def to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def pick(value, idx, ntx):
    """Value of one field for transcript number idx. Single values apply to all transcripts."""
    parts = str(value).split(";")
    if len(parts) == 1:
        return parts[0]
    if len(parts) == ntx:
        return parts[idx]
    Counter.ambiguous += 1
    return parts[idx] if idx < len(parts) else parts[0]


def truthy(x):
    return str(x).strip().upper() in {"YES", "Y", "1", "TRUE"}


def present(x):
    return str(x).strip() not in {"", ".", "-"}


def best_transcript(rows, gene, pos, ref1, alt1):
    """Return (row, transcript_index, matched, n_transcripts) with the best-ranked candidate."""
    best, best_score = None, None
    for r in rows:
        ids = r["Ensembl_transcriptid"].split(";")
        n = len(ids)
        for i in range(n):
            match_aa = (pick(r["aaref"], i, n) == ref1 and pick(r["aaalt"], i, n) == alt1
                        and pick(r["aapos"], i, n) == str(pos))
            score = (match_aa, pick(r["genename"], i, n) == gene, present(pick(r["MANE"], i, n)),
                     truthy(pick(r["Ensembl_canonical"], i, n)))
            if best_score is None or score > best_score:
                best, best_score = (r, i, n), score
    return best[0], best[1], best[2], best_score[0]


def best_predictor(rows, col, gene, pos, ref1, alt1):
    """Best-ranked score for `col` among transcripts whose protein change matches ClinVar."""
    best, best_score = np.nan, None
    for r in rows:
        ids = r["Ensembl_transcriptid"].split(";")
        n = len(ids)
        for i in range(n):
            if not (pick(r["aaref"], i, n) == ref1 and pick(r["aaalt"], i, n) == alt1
                    and pick(r["aapos"], i, n) == str(pos)):
                continue
            x = to_float(pick(r[col], i, n))
            if np.isnan(x):
                continue
            score = (pick(r["genename"], i, n) == gene, present(pick(r["MANE"], i, n)),
                     truthy(pick(r["Ensembl_canonical"], i, n)))
            if best_score is None or score > best_score:
                best, best_score = x, score
    return best


def main(raw_path, variant_paths, out_path):
    raw = pd.read_csv(raw_path, sep="\t", dtype=str, keep_default_na=False)
    v = pd.concat([pd.read_csv(p, usecols=["variant_key", "gene", "pos", "ref_aa", "alt_aa"])
                   for p in variant_paths]).drop_duplicates("variant_key").reset_index(drop=True)
    need = ["variant_key", "aaref", "aaalt", "aapos", "genename", "Ensembl_transcriptid", "MANE",
            "Ensembl_canonical"] + CONSERVATION_COLS + FREQUENCY_COLS + PREDICTOR_COLS
    missing_cols = [c for c in need if c not in raw.columns]
    if missing_cols:
        print("NOTE: columns absent from the raw file (their outputs will be empty):", missing_cols)
        for c in missing_cols:
            raw[c] = ""
    groups = {k: g.to_dict("records") for k, g in raw.groupby("variant_key")}

    out = []
    for _, var in v.iterrows():
        rows = groups.get(var["variant_key"])
        rec = {"variant_key": var["variant_key"], "in_dbnsfp": int(rows is not None)}
        if rows is None:
            out.append(rec)
            continue
        ref1, alt1 = AA1.get(var["ref_aa"]), AA1.get(var["alt_aa"])
        r, i, n, matched = best_transcript(rows, var["gene"], int(var["pos"]), ref1, alt1)
        rec.update({"tx_matched": int(matched), "n_raw_rows": len(rows),
                    "chosen_transcript": pick(r["Ensembl_transcriptid"], i, n)})
        for c in CONSERVATION_COLS:                     # position-level
            rec[c] = to_float(pick(r[c], i, n))
        seen = False
        for c in FREQUENCY_COLS:                        # variant-level; missing = not observed
            x = to_float(pick(r[c], i, n))
            seen |= not np.isnan(x)
            rec[AF_RENAME[c]] = 0.0 if np.isnan(x) else x
        rec["af_observed"] = int(seen)
        for c in PREDICTOR_COLS:                        # transcript-specific: only if protein change agrees
            rec[c] = best_predictor(rows, c, var["gene"], int(var["pos"]), ref1, alt1) if matched else np.nan
        out.append(rec)

    ann = pd.DataFrame(out)
    ann.to_csv(out_path, index=False)

    n = len(ann)
    found = int(ann["in_dbnsfp"].sum())
    print(f"{n} variants | {found} found in dbNSFP ({100 * found / n:.1f}%) | "
          f"{n - found} not found (left empty)")
    f = ann[ann["in_dbnsfp"] == 1]
    print(f"Transcript protein change agreed with ClinVar for {int(f['tx_matched'].sum())} of {found} "
          f"({100 * f['tx_matched'].mean():.1f}%); {int((f['n_raw_rows'] > 1).sum())} variants had >1 raw row")
    print(f"Fields whose ';'-list length matched neither 1 nor the transcript count: {Counter.ambiguous}")
    cols = [c for c in ann.columns if c not in ("variant_key", "chosen_transcript")]
    print("\nPercent missing per column among variants found in dbNSFP:")
    print((100 * f[cols].isna().mean()).round(1).to_string())
    print(f"\nWrote {out_path}")
    if found and f["tx_matched"].mean() < 0.9:
        print("WARNING: <90% of variants matched a transcript with the same protein change. Check the "
              "raw file (head dbnsfp_raw.tsv) - the aaref/aaalt/aapos or transcript layout may differ "
              "from what this script assumes.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--out", default="data/annotations.csv")
    a = ap.parse_args()
    main(a.raw, a.variants, a.out)
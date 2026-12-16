"""Prepare the Findlay et al. 2018 BRCA1 saturation-genome-editing (SGE) data as an external test set.

Step 0 - look at the file (Excel supplementary table or CSV):
    python src/prepare_findlay.py --findlay data/raw/NIHMS1501643-supplement-2.xlsx --list-columns
Step 1 - build the test set (needs your private dbNSFP link, same as fetch_dbnsfp.py):
    python src/prepare_findlay.py --findlay data/raw/NIHMS1501643-supplement-2.xlsx --url "%DBNSFP_URL%" ^
        --tbi data/raw/dbNSFP5.4a_grch38.gz.tbi --labeled data/labeled.csv --vus data/vus.csv --out-dir data
Step 2 - annotate it with the existing script:
    python src/prepare_annotations.py --raw data/dbnsfp_findlay_raw.tsv ^
        --variants data/findlay_variants.csv --out data/annotations_findlay.csv

What it does
  * keeps single-nucleotide missense variants (protein change parsed from the protein column)
  * label: FUNC -> 0 (functional), LOF -> 1 (non-functional ~ "pathogenic"); INT (intermediate) dropped
  * Findlay coordinates are GRCh37 (hg19). dbNSFP's GRCh38 file also carries hg19_chr/hg19_pos columns,
    so variants are mapped to GRCh38 variant keys through dbNSFP itself (no liftover tool needed)
  * flags variants that also have a high-review ClinVar label (needed to avoid leakage in eval_brca1.py)
    and prints how often the two label sources agree (a sanity check on label direction)

NOTE: column names of the Findlay supplementary table were not verified when this was written. The
script auto-detects them and prints what it chose; override with --col-* if a guess is wrong.
"""

import argparse
import csv
import fnmatch
import os
import re
import sys

import numpy as np
import pandas as pd

from fetch_dbnsfp import (DEFAULT_COLS, ESSENTIAL, Source, fetch_lines, find_col, read_header,
                          tbx_cache)

AA3 = {"Ala", "Arg", "Asn", "Asp", "Cys", "Gln", "Glu", "Gly", "His", "Ile",
       "Leu", "Lys", "Met", "Phe", "Pro", "Ser", "Thr", "Trp", "Tyr", "Val"}
ONE2THREE = dict(A="Ala", R="Arg", N="Asn", D="Asp", C="Cys", Q="Gln", E="Glu", G="Gly", H="His",
                 I="Ile", L="Leu", K="Lys", M="Met", F="Phe", P="Pro", S="Ser", T="Thr", W="Trp",
                 Y="Tyr", V="Val")
PROT_RE = re.compile(r"p\.\(?([A-Z][a-z]{2}|[A-Z])(\d+)([A-Z][a-z]{2}|[A-Z])\)?")


def parse_protein(s):
    """'p.Arg1699Gln' / 'p.R1699Q' / 'NP_009225.1:p.Arg1699Gln' -> ('Arg', 1699, 'Gln') or None."""
    m = PROT_RE.search(str(s))
    if not m:
        return None
    r, pos, a = m.group(1), int(m.group(2)), m.group(3)
    r, a = ONE2THREE.get(r, r), ONE2THREE.get(a, a)
    return (r, pos, a) if r in AA3 and a in AA3 and r != a else None


def func_label(s):
    t = str(s).strip().upper()
    if t.startswith("FUNC"):
        return 0.0
    if t.startswith("LOF") or t.startswith("NON") or "LOSS" in t:
        return 1.0
    return np.nan                                    # INT / intermediate / missing


def read_table(path, sheet=None):
    if path.lower().endswith((".xlsx", ".xls")):
        if sheet is not None and str(sheet).isdigit():
            sheet = int(sheet)
        raw = pd.read_excel(path, sheet_name=sheet if sheet is not None else 0, header=None)
        hdr = 0
        for i in range(min(25, len(raw))):           # header row may be preceded by title rows
            cells = [str(c).strip().lower() for c in raw.iloc[i].tolist()]
            if any(c.startswith("chrom") for c in cells) and any("pos" in c for c in cells):
                hdr = i
                break
        df = raw.iloc[hdr + 1:].copy()
        df.columns = [str(c).strip() for c in raw.iloc[hdr]]
        return df.reset_index(drop=True)
    return pd.read_csv(path, sep=None, engine="python")


def pick(cols, patterns, override=None):
    if override:
        if override not in cols:
            sys.exit(f"ERROR: column {override!r} not found. Columns: {cols}")
        return override
    for pat in patterns:
        for c in cols:
            if fnmatch.fnmatch(c.strip().lower(), pat.lower()):
                return c
    return None


def main(a):
    os.makedirs(a.out_dir, exist_ok=True)
    if a.list_columns and a.findlay.lower().endswith((".xlsx", ".xls")):
        print("Sheets:", pd.ExcelFile(a.findlay).sheet_names)
    df = read_table(a.findlay, a.sheet)
    cols = [str(c) for c in df.columns]
    if a.list_columns:
        for i, c in enumerate(cols):
            print(f"{i:3d}  {c}")
        print(f"\n{len(df)} rows. First rows:")
        print(df.head(3).to_string())
        return
    if not (a.url and a.tbi):
        sys.exit("ERROR: --url and --tbi are required (unless --list-columns)")

    pos_pats = (["position (hg38)", "*hg38*"] if a.build == "hg38" else ["position (hg19)", "*hg19*"]) \
        + ["position*", "pos*"]
    sel = {
        "chrom": pick(cols, ["chromosome", "chrom", "chr"], a.col_chr),
        "pos": pick(cols, pos_pats, a.col_pos),
        "ref": pick(cols, ["reference", "ref", "ref*"], a.col_ref),
        "alt": pick(cols, ["alt", "alternate", "alternative", "alt*"], a.col_alt),
        "protein": pick(cols, ["protein_variant", "protein variant", "*protein*", "hgvs_p*"], a.col_protein),
        "class": pick(cols, ["func.class", "func_class", "function_class", "function class",
                             "*func*class*", "*class*"], a.col_class),
        "score": pick(cols, ["function.score.mean", "function_score*", "*function*score*", "*score*"],
                      a.col_score),
        "aa_ref": pick(cols, ["aa_ref"]), "aa_pos": pick(cols, ["aa_pos"]), "aa_alt": pick(cols, ["aa_alt"]),
    }
    print("Column choices:", sel)
    missing = [k for k in ("chrom", "pos", "ref", "alt", "protein") if sel[k] is None]
    if missing:
        sys.exit(f"ERROR: could not detect {missing}. Run --list-columns and pass --col-* overrides.")

    t = pd.DataFrame({
        "chrom": df[sel["chrom"]].astype(str).str.strip().str.replace(r"^chr", "", regex=True)
                                 .str.replace(r"\.0$", "", regex=True),
        "cpos": pd.to_numeric(df[sel["pos"]], errors="coerce"),
        "ref": df[sel["ref"]].astype(str).str.upper().str.strip(),
        "alt": df[sel["alt"]].astype(str).str.upper().str.strip(),
        "protein_variant": df[sel["protein"]].astype(str)})
    t["func_class"] = df[sel["class"]].astype(str) if sel["class"] else np.nan
    t["function_score"] = pd.to_numeric(df[sel["score"]], errors="coerce") if sel["score"] else np.nan
    have_aa = all(sel[k] for k in ("aa_ref", "aa_pos", "aa_alt"))
    if have_aa:   # the table's own amino-acid columns are more reliable than parsing the text
        t["aa_ref_raw"] = df[sel["aa_ref"]].astype(str).str.strip()
        t["aa_pos_raw"] = pd.to_numeric(df[sel["aa_pos"]], errors="coerce")
        t["aa_alt_raw"] = df[sel["aa_alt"]].astype(str).str.strip()
    n0 = len(t)

    t = t[t["ref"].isin(list("ACGT")) & t["alt"].isin(list("ACGT")) & t["cpos"].notna()]

    def parse_row(r):
        if have_aa and pd.notna(r["aa_pos_raw"]):
            ref = ONE2THREE.get(r["aa_ref_raw"], r["aa_ref_raw"].title()[:3])
            alt = ONE2THREE.get(r["aa_alt_raw"], r["aa_alt_raw"].title()[:3])
            if ref in AA3 and alt in AA3 and ref != alt:
                return (ref, int(r["aa_pos_raw"]), alt)
            return None                                  # synonymous, nonsense or unparseable
        return parse_protein(r["protein_variant"])
    parsed = t.apply(parse_row, axis=1)
    t = t[parsed.notna()].copy()
    t[["ref_aa", "pos", "alt_aa"]] = pd.DataFrame(parsed[parsed.notna()].tolist(), index=t.index)
    print(f"{n0} table rows -> {len(t)} single-nucleotide missense variants")

    if sel["class"]:
        t["label"] = t["func_class"].map(func_label)
    elif a.lof_threshold is not None and a.func_threshold is not None:
        s = t["function_score"]
        t["label"] = np.where(s <= a.lof_threshold, 1.0, np.where(s >= a.func_threshold, 0.0, np.nan))
    else:
        sys.exit("ERROR: no class column found; pass --col-class or both --lof-threshold/--func-threshold")
    print("Class counts:", t["func_class"].value_counts(dropna=False).to_dict() if sel["class"] else "(thresholds)")
    t = t[t["label"].notna()].copy()
    t["label"] = t["label"].astype(int)
    print(f"{len(t)} with a definite label (LOF=1: {int(t['label'].sum())}, FUNC=0: {int((t['label'] == 0).sum())})")

    # ---- map to GRCh38 keys through dbNSFP's own coordinate columns
    src = Source(a.url)
    names = read_header(src)
    ix = {k: find_col(names, pats) for k, pats in ESSENTIAL.items()}
    if any(v is None for v in ix.values()):
        sys.exit(f"ERROR: could not find chr/pos/ref/alt in the dbNSFP header: {ix}")
    i19c, i19p = find_col(names, ["hg19_chr"]), find_col(names, ["hg19_pos(1-based)", "hg19_pos*"])
    if a.build == "hg19" and (i19c is None or i19p is None):
        sys.exit("ERROR: dbNSFP header has no hg19_chr / hg19_pos columns; use --build hg38 or "
                 "lift the coordinates over yourself.")
    keep = []
    for p in DEFAULT_COLS:
        keep += [i for i, n in enumerate(names) if fnmatch.fnmatch(n.lstrip("#").lower(), p.lower())]
    keep = [i for i in dict.fromkeys(keep) if "clinvar" not in names[i].lower()]

    wanted = set(zip(t["chrom"], t["cpos"].astype(int), t["ref"], t["alt"]))
    lines = fetch_lines(src, tbx_cache(a.tbi), a.chrom, a.region_start, a.region_end)
    kmap, raw_rows = {}, []
    for line in lines:
        f = line.split("\t")
        c, p = (f[i19c], f[i19p]) if a.build == "hg19" else (f[ix["chr"]], f[ix["pos"]])
        if not p.isdigit():
            continue
        k = (c.replace("chr", ""), int(p), f[ix["ref"]], f[ix["alt"]])
        if k in wanted:
            k38 = f"{f[ix['chr']].replace('chr', '')}:{f[ix['pos']]}:{f[ix['ref']]}:{f[ix['alt']]}"
            kmap[k] = k38
            raw_rows.append([k38] + [f[i] for i in keep])
    print(f"dbNSFP: scanned {len(lines)} rows ({src.n_bytes / 1e6:.1f} MB downloaded); "
          f"matched {len(kmap)} of {len(wanted)} Findlay variants")

    t["variant_key"] = [kmap.get(k) for k in zip(t["chrom"], t["cpos"].astype(int), t["ref"], t["alt"])]
    t = t[t["variant_key"].notna()].copy()
    conflict = t.groupby("variant_key")["label"].nunique()
    t = t[~t["variant_key"].isin(conflict[conflict > 1].index)].drop_duplicates("variant_key")
    t["gene"] = "BRCA1"

    # ---- overlap with ClinVar labels / VUS
    t["in_clinvar_labeled"], t["clinvar_label"], t["in_vus"] = 0, np.nan, 0
    if a.labeled:
        lab = pd.read_csv(a.labeled)[["variant_key", "label"]].drop_duplicates("variant_key")
        lab = lab.rename(columns={"label": "clinvar_label"}).set_index("variant_key")["clinvar_label"]
        t["clinvar_label"] = t["variant_key"].map(lab)
        t["in_clinvar_labeled"] = t["clinvar_label"].notna().astype(int)
    if a.vus:
        t["in_vus"] = t["variant_key"].isin(set(pd.read_csv(a.vus)["variant_key"])).astype(int)

    out_cols = ["variant_key", "gene", "pos", "ref_aa", "alt_aa", "label", "function_score", "func_class",
                "protein_variant", "in_clinvar_labeled", "clinvar_label", "in_vus"]
    t[out_cols].to_csv(f"{a.out_dir}/findlay_variants.csv", index=False)
    final_keys = set(t["variant_key"])
    with open(f"{a.out_dir}/dbnsfp_findlay_raw.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["variant_key"] + [names[i].lstrip("#") for i in keep])
        for r in raw_rows:
            if r[0] in final_keys:
                w.writerow(r)

    print(f"\nFinal Findlay test set: {len(t)} variants, {int(t['label'].sum())} LOF "
          f"({100 * t['label'].mean():.1f}%)")
    print(f"  overlap with high-review ClinVar labels: {int(t['in_clinvar_labeled'].sum())}; "
          f"with ClinVar VUS: {int(t['in_vus'].sum())}")
    ov = t[t["in_clinvar_labeled"] == 1]
    if len(ov):
        print("  agreement of Findlay label (rows) with ClinVar label (cols) on the overlap:")
        print(pd.crosstab(ov["label"], ov["clinvar_label"].astype(int)))
        print(f"  accuracy of 'LOF == pathogenic' on the overlap: {(ov['label'] == ov['clinvar_label']).mean():.3f} "
              f"(near 1 means the label direction is right; near 0 means flipped)")
    print(f"\nWrote {a.out_dir}/findlay_variants.csv and dbnsfp_findlay_raw.tsv. Next:\n"
          f"  python src/prepare_annotations.py --raw {a.out_dir}/dbnsfp_findlay_raw.tsv "
          f"--variants {a.out_dir}/findlay_variants.csv --out {a.out_dir}/annotations_findlay.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--findlay", required=True, help="supplementary table (.xlsx or .csv/.tsv)")
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--list-columns", action="store_true")
    ap.add_argument("--build", choices=["hg19", "hg38"], default="hg19",
                    help="genome build of the coordinates in the Findlay table")
    ap.add_argument("--url"); ap.add_argument("--tbi")
    ap.add_argument("--labeled", default=None); ap.add_argument("--vus", default=None)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--chrom", default="17")
    ap.add_argument("--region-start", type=int, default=43040000, help="GRCh38 BRCA1 region to scan")
    ap.add_argument("--region-end", type=int, default=43130000)
    for k in ("chr", "pos", "ref", "alt", "protein", "class", "score"):
        ap.add_argument(f"--col-{k}", default=None)
    ap.add_argument("--lof-threshold", type=float, default=None)
    ap.add_argument("--func-threshold", type=float, default=None)
    main(ap.parse_args())
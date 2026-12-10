"""Step 1: curate ClinVar missense variants into a labeled table.

Input : ClinVar variant_summary.txt.gz (tab_delimited directory; README section 2).
        For reproducibility use the MONTHLY ARCHIVE copy (tab_delimited/archive/
        variant_summary_YYYY-MM.txt.gz) rather than the weekly-updated latest file, and
        verify the download with the md5 file if one is provided.
Output: labeled.csv (pathogenic=1 / benign=0, high review status only)
        vus.csv     (uncertain significance, kept aside for qualitative analysis)

Format notes from the ClinVar README that this script relies on:
  * One row per AlleleID PER ASSEMBLY (GRCh37 and GRCh38 lines) -> we keep GRCh38 only.
  * ClinicalSignificance is the aggregate GERMLINE classification and may be a
    semicolon-separated list -> only single, unambiguous values are used as labels.
    (ClinSigSimple can disagree with it, so it is not used.)
  * GeneSymbol is a comma-separated list for variants overlapping several genes
    (GeneID is -1 then) -> the gene is taken from the transcript in the variant Name.
  * Since Aug 2020 a row carries EITHER VCF-style columns (PositionVCF/ReferenceAlleleVCF/
    AlternateAlleleVCF) OR Start/ReferenceAllele/AlternateAllele, not both -> variant_key
    uses the VCF columns and falls back to the others (identical for SNVs).
  * VariationID can be a string like 'clinvar:12345' for included variants -> AlleleID
    is the identifier we keep.
"""

import argparse
import os
import re
import sys

import pandas as pd

GENES = ["BRCA1", "BRCA2", "PALB2", "ATM", "CHEK2"]

PATHOGENIC = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
BENIGN = {"Benign", "Likely benign", "Benign/Likely benign"}
# >= 2-star review status (check the printed ReviewStatus counts against these strings)
HIGH_REVIEW = {
    "practice guideline",
    "reviewed by expert panel",
    "criteria provided, multiple submitters, no conflicts",
}

AA3 = {"Ala", "Arg", "Asn", "Asp", "Cys", "Gln", "Glu", "Gly", "His", "Ile",
       "Leu", "Lys", "Met", "Phe", "Pro", "Ser", "Thr", "Trp", "Tyr", "Val"}
PROT_RE = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)")
GENE_IN_NAME_RE = re.compile(r"\(([A-Za-z0-9_.\-]+)\):c\.")      # NM_007294.4(BRCA1):c.5096G>A
TARGET_GENE_RE = r"(?:^|[,;\s])(?:%s)(?:$|[,;\s])" % "|".join(GENES)

REQUIRED = ["AlleleID", "Type", "Name", "GeneSymbol", "ClinicalSignificance", "ReviewStatus",
            "Assembly", "Chromosome", "PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF"]
FALLBACK_COLS = ["Start", "ReferenceAllele", "AlternateAllele"]


def parse_missense(name):
    """'NM_007294.4(BRCA1):c.5096G>A (p.Arg1699Gln)' -> ('Arg', 1699, 'Gln') or None."""
    m = PROT_RE.search(str(name))
    if not m:
        return None
    ref, pos, alt = m.group(1), int(m.group(2)), m.group(3)
    if ref in AA3 and alt in AA3 and ref != alt:
        return ref, pos, alt
    return None


def _clean_alleles(s):
    s = s.astype("string").str.upper().str.strip()
    return s.where(s.isin(list("ACGT"))) # SNVs only; 'na', '-', '' etc. become missing


def build_variant_key(df):
    """chrom:pos:ref:alt (GRCh38). Returns (key Series with <NA> where unusable, n_fallback)."""
    chrom = df["Chromosome"].astype("string").str.replace(r"^chr", "", regex=True)
    pos = pd.to_numeric(df["PositionVCF"], errors="coerce")
    ref = _clean_alleles(df["ReferenceAlleleVCF"])
    alt = _clean_alleles(df["AlternateAlleleVCF"])
    n_fallback = 0
    if all(c in df.columns for c in FALLBACK_COLS):
        need = pos.isna() | ref.isna() | alt.isna()
        n_fallback = int(need.sum())
        pos = pos.where(~need, pd.to_numeric(df["Start"], errors="coerce"))
        ref = ref.where(~need, _clean_alleles(df["ReferenceAllele"]))
        alt = alt.where(~need, _clean_alleles(df["AlternateAllele"]))
    ok = pos.notna() & (pos > 0) & ref.notna() & alt.notna() & chrom.notna()
    # Int64 conversion avoids '43045712.0' style keys when the column was read as float
    key = chrom + ":" + pos.round().astype("Int64").astype("string") + ":" + ref + ":" + alt
    return key.where(ok), n_fallback


def show_counts(df, col, n=12):
    print(f"\n{col} (top {n}):")
    print(df[col].fillna("<missing>").value_counts().head(n).to_string())


def main(clinvar_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(clinvar_path, sep="\t", low_memory=False)
    df = df.rename(columns=lambda c: c.lstrip("#"))
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit(f"Missing expected columns {missing}. Columns found: {list(df.columns)}")

    n0 = len(df)
    
    # 1) rows whose GeneSymbol list mentions a target gene (multi-gene lists included)
    df = df[df["GeneSymbol"].fillna("").str.contains(TARGET_GENE_RE, regex=True)]
    n_multi = int(df["GeneSymbol"].str.contains(r"[,;]").sum())

    # 2) one row per allele: GRCh38 line only
    df = df[df["Assembly"] == "GRCh38"]
    print(f"{n0} ClinVar rows -> {len(df)} GRCh38 rows mentioning a target gene "
          f"({n_multi} with multi-gene GeneSymbol lists)")
    for col in ["Type", "OriginSimple", "ReviewStatus", "ClinicalSignificance"]:
        if col in df.columns:
            show_counts(df, col)

    # 3) simple SNVs; drop purely somatic origin (ClinicalSignificance is germline already)
    df = df[df["Type"] == "single nucleotide variant"]
    if "OriginSimple" in df.columns:
        df = df[df["OriginSimple"].fillna("").str.lower() != "somatic"]

    # 4) missense only, with gene taken from the transcript in the variant Name
    parsed = df["Name"].map(parse_missense)
    df = df[parsed.notna()].copy()
    df[["ref_aa", "pos", "alt_aa"]] = pd.DataFrame(parsed[parsed.notna()].tolist(), index=df.index)
    gene = df["Name"].str.extract(GENE_IN_NAME_RE, expand=False)
    single = ~df["GeneSymbol"].str.contains(r"[,;]")
    gene = gene.where(gene.notna(), df["GeneSymbol"].where(single))
    df["gene"] = gene
    df = df[df["gene"].isin(GENES)].copy()
    print(f"\n{len(df)} missense SNVs assigned to a target gene")

    # 5) variant key; drop rows without a usable genomic position/alleles
    df["variant_key"], n_fb = build_variant_key(df)
    bad_key = df["variant_key"].isna()
    print(f"{n_fb} rows used Start/ReferenceAllele/AlternateAllele because VCF columns were empty; "
          f"dropped {int(bad_key.sum())} rows with no usable position/alleles")
    df = df[~bad_key]

    # 6) VUS set (any review status), kept aside
    # includes the newer VUS-high / VUS-mid / VUS-low tiers (e.g. "Uncertain significance/VUS-high")
    vus = df[df["ClinicalSignificance"].fillna("").str.startswith("Uncertain significance")]
    vus = vus.drop_duplicates("variant_key")

    # 7) labeled set: high review status, single unambiguous germline classification
    lab = df[df["ReviewStatus"].isin(HIGH_REVIEW)].copy()
    multi = lab["ClinicalSignificance"].fillna("").str.contains(";")
    print(f"{int(multi.sum())} high-review rows excluded because ClinicalSignificance has several values")
    lab["label"] = lab["ClinicalSignificance"].map(
        lambda s: 1 if s in PATHOGENIC else (0 if s in BENIGN else None))
    lab = lab[lab["label"].notna()].copy()
    lab["label"] = lab["label"].astype(int)

    # 8) drop duplicate keys; drop keys whose records disagree
    nlab = lab.groupby("variant_key")["label"].nunique()
    conflicted = nlab[nlab > 1].index
    lab = lab[~lab["variant_key"].isin(conflicted)].drop_duplicates("variant_key")
    print(f"dropped {len(conflicted)} variants with conflicting labels")

    keep = [c for c in ["variant_key", "AlleleID", "VariationID", "gene", "pos", "ref_aa", "alt_aa",
                        "label", "ClinicalSignificance", "ReviewStatus"] if c in lab.columns]
    lab[keep].reset_index(drop=True).to_csv(f"{out_dir}/labeled.csv", index=False)
    vus[[c for c in keep if c != "label"]].to_csv(f"{out_dir}/vus.csv", index=False)

    print("\nLabeled variants per gene/class (put this table in your progress report):")
    print(pd.crosstab(lab["gene"], lab["label"].map({0: "benign", 1: "pathogenic"})))
    print(f"\nVUS set: {len(vus)} variants")
    if len(lab) == 0:
        print("\nNo labeled variants: compare the ReviewStatus / ClinicalSignificance counts above "
              "with HIGH_REVIEW / PATHOGENIC / BENIGN at the top of this script.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clinvar", required=True)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    main(a.clinvar, a.out)
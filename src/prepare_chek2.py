"""Prepare the CHK2 (CHEK2) yeast-complementation variant effect map (Gebbia et al. 2024, Cell Genomics /
Roth lab; MaveDB urn:mavedb:00001205-a-1) as a third external test set.

Inputs
  --s5   Table S5 'All CHK2 amino acid scores' (mmc2.csv): one row per amino-acid change, with score,
         error, Filter_CI, Filter_Hypercomplement.
  --s6   Table S6 'CHEK2 codons' (mmc3.csv): one row per codon change, with hgvsc (c. notation),
         codonChange and aaChange. Used only to find which amino-acid changes a SINGLE-nucleotide change
         can produce and which nucleotide change that is (dbNSFP has rows for SNVs only).
  --dbnsfp  dbNSFP rows for the CHEK2 region, from
         python src/fetch_dbnsfp.py --url "%DBNSFP_URL%" --tbi data/raw/dbNSFP5.4a_grch38.gz.tbi ^
             --region 22:28687000-28745000 --gene CHEK2 --out data/dbnsfp_chek2_region.tsv
         Used only to turn each SNV into a GRCh38 variant_key (chrom:pos:ref:alt).

  python src/prepare_chek2.py --s5 data/raw/mmc2.csv --s6 data/raw/mmc3.csv --dbnsfp data/dbnsfp_chek2_region.tsv ^
      --labeled data/labeled.csv --vus data/vus.csv --out-dir data [--quality hiq|scored] [--cutoff 0.5]
Then annotate with the existing scripts (same private dbNSFP link):
  python src/fetch_dbnsfp.py --url "%DBNSFP_URL%" --tbi data/raw/dbNSFP5.4a_grch38.gz.tbi ^
      --variants data/chek2_variants.csv --out data/dbnsfp_chek2_raw.tsv
  python src/prepare_annotations.py --raw data/dbnsfp_chek2_raw.tsv --variants data/chek2_variants.csv ^
      --out data/annotations_chek2.csv

Labels (missense only; the model never sees the functional scores):
  score < --cutoff (0.5, the paper's damaging/tolerated cutoff) -> 1 (loss of function); otherwise 0.
  --quality hiq    : Filter_CI false and Filter_Hypercomplement false (the paper's 'HiQ' set, ~4,600 changes; default)
  --quality scored : every scored change except hypercomplementing ones (score above the synonymous level)
Only changes reachable by a single-nucleotide change are kept (the rest have no dbNSFP row).
Output columns follow prepare_brca2.py: variant_key, gene, pos, ref_aa, alt_aa, label, in_clinvar_labeled,
  in_clinvar_vus, category, subdomain, mave_score (+ mave_error)."""

import argparse
import os
import re

import pandas as pd

ONE2THREE = dict(A="Ala", R="Arg", N="Asn", D="Asp", C="Cys", Q="Gln", E="Glu", G="Gly", H="His",
                 I="Ile", L="Leu", K="Lys", M="Met", F="Phe", P="Pro", S="Ser", T="Thr", W="Trp",
                 Y="Tyr", V="Val")
COMP = str.maketrans("ACGT", "TGCA")


def comp(s):
    return s.translate(COMP)


def load_scores(path, quality):
    d = pd.read_csv(path)
    n0 = len(d)
    d = d[d["type"] == "missense"].copy()
    p = d["aaChange"].astype(str).str.extract(r"^([A-Z])(\d+)([A-Z])$")
    d = d[p.notna().all(axis=1)].copy()
    d["ref1"], d["pos"], d["alt1"] = p[0], p[1].astype(int), p[2]
    d = d[d["score"].notna()]
    n_scored = len(d)
    hyper = d["Filter_Hypercomplement"].astype(str).str.upper() == "TRUE"
    ci = d["Filter_CI"].astype(str).str.upper() == "TRUE"
    d = d[~hyper & ~ci] if quality == "hiq" else d[~hyper]
    print(f"S5: {n0} rows; {n_scored} scored missense; {int(hyper.sum())} hypercomplementing dropped; "
          f"{len(d)} kept ({quality})")
    return d


def load_snvs(path):
    """One row per (aaChange, c.pos, c.ref, c.alt) for codon changes that differ by exactly one base."""
    b = pd.read_csv(path)
    b = b[b["type"] == "missense"].copy()
    b = b[b["codonChange"].astype(str).str.match(r"^[ACGT]{3}\d+[ACGT]{3}$")]
    b["ndiff"] = b["codonChange"].map(lambda x: sum(i != j for i, j in zip(x[:3], x[-3:])))
    b = b[b["ndiff"] == 1]
    m = b["hgvsc"].astype(str).str.extract(r"^c\.(\d+)([ACGT])>([ACGT])$")
    b = b[m.notna().all(axis=1)].copy()
    b["cpos"], b["cref"], b["calt"] = m[0].astype(int), m[1], m[2]
    b = b[["aaChange", "cpos", "cref", "calt"]].drop_duplicates()
    print(f"S6: {len(b)} single-nucleotide missense codon changes covering {b['aaChange'].nunique()} amino-acid changes")
    return b


def _plist(v, n):
    """dbNSFP gives one value or a ';'-list with one entry per transcript; broadcast single values."""
    p = str(v).split(";")
    return p * n if len(p) == 1 else p


def load_dbnsfp(path):
    d = pd.read_csv(path, sep="\t", dtype=str)
    need = ["variant_key", "aaref", "aaalt", "aapos"]
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise SystemExit(f"{path} lacks columns {miss}; re-run fetch_dbnsfp.py --region (found {list(d.columns)[:12]})")
    k = d["variant_key"].str.split(":", expand=True)
    d["chrom"], d["gpos"], d["gref"], d["galt"] = k[0], k[1].astype(int), k[2], k[3]
    # Protein numbering differs between transcripts, so use only the canonical one (Ensembl_canonical == YES,
    # else MANE == Select). Without those columns every transcript's numbering is used (less safe).
    use_canon = "Ensembl_canonical" in d.columns or "MANE" in d.columns
    rows, n_canon, tx_used = [], 0, {}
    for r in d.to_dict("records"):
        ap = str(r["aapos"]).split(";")
        n = len(ap)
        ar, aa = _plist(r["aaref"], n), _plist(r["aaalt"], n)
        idx = list(range(n))
        if use_canon:
            can = _plist(r.get("Ensembl_canonical", "."), n)
            mane = _plist(r.get("MANE", "."), n)
            idx = [i for i in range(n) if can[i] == "YES"] or [i for i in range(n) if mane[i] == "Select"]
            n_canon += bool(idx)
            tx = str(r.get("Ensembl_transcriptid", "")).split(";")
            for i in idx:
                if i < len(tx):
                    tx_used[tx[i]] = tx_used.get(tx[i], 0) + 1
        for i in idx:
            if i < len(ar) and i < len(aa) and ap[i].lstrip("-").isdigit() and ar[i] in ONE2THREE and aa[i] in ONE2THREE:
                rows.append((r["variant_key"], r["gref"], r["galt"], f"{ar[i]}{int(ap[i])}{aa[i]}"))
    out = pd.DataFrame(rows, columns=["variant_key", "gref", "galt", "aaChange"]).drop_duplicates()
    print(f"dbNSFP region file: {len(d)} rows, {out['aaChange'].nunique()} distinct protein changes")
    if use_canon:
        print(f"canonical transcript found in {n_canon} of {len(d)} rows; transcript(s) used: "
              f"{', '.join(f'{t} ({c})' for t, c in sorted(tx_used.items(), key=lambda x: -x[1])[:3])}")
        if n_canon < 0.8 * len(d):
            print("WARNING: the canonical/MANE transcript is missing in over 20% of rows; check the region file.")
    return out


def main(a):
    os.makedirs(a.out_dir, exist_ok=True)
    sc = load_scores(a.s5, a.quality)
    snv = load_snvs(a.s6)
    db = load_dbnsfp(a.dbnsfp)

    j = snv.merge(db, on="aaChange", how="inner")
    # strand: the same-strand reading means dbNSFP ref/alt == coding ref/alt; minus strand means complement.
    same = int(((j["gref"] == j["cref"]) & (j["galt"] == j["calt"])).sum())
    minus = int(((j["gref"] == j["cref"].map(comp)) & (j["galt"] == j["calt"].map(comp))).sum())
    strand = "-" if minus >= same else "+"
    print(f"strand check: coding-strand match {same}, complement match {minus} -> gene is on the {strand} strand "
          f"(CHEK2 is expected to be on the minus strand)")
    if max(same, minus) < 0.5 * len(snv):
        print("WARNING: fewer than half of the S6 SNVs matched a dbNSFP row by protein change and nucleotides. "
              "Check that --dbnsfp holds the CHEK2 region and the same protein numbering (543 residues).")
    if strand == "-":
        ok = (j["gref"] == j["cref"].map(comp)) & (j["galt"] == j["calt"].map(comp))
    else:
        ok = (j["gref"] == j["cref"]) & (j["galt"] == j["calt"])
    j = j[ok]

    d = sc.merge(j[["aaChange", "variant_key"]].drop_duplicates(), on="aaChange", how="inner")
    print(f"{d['aaChange'].nunique()} amino-acid changes have a score AND a single-nucleotide route "
          f"({len(d)} variant_keys; {int(d.groupby('aaChange')['variant_key'].nunique().gt(1).sum())} changes "
          "reachable by more than one SNV)")
    d["label"] = (d["score"] < a.cutoff).astype(int)
    out = pd.DataFrame({
        "variant_key": d["variant_key"], "gene": "CHEK2", "pos": d["pos"],
        "ref_aa": d["ref1"].map(ONE2THREE), "alt_aa": d["alt1"].map(ONE2THREE), "label": d["label"],
        "category": d["label"].map({1: "damaging", 0: "tolerated"}), "subdomain": "",
        "mave_score": d["score"], "mave_error": d["error"]})
    out = out.drop_duplicates("variant_key")
    lab = set(pd.read_csv(a.labeled, usecols=["variant_key"])["variant_key"])
    vus = set(pd.read_csv(a.vus, usecols=["variant_key"])["variant_key"])
    out["in_clinvar_labeled"] = out["variant_key"].isin(lab).astype(int)
    out["in_clinvar_vus"] = out["variant_key"].isin(vus).astype(int)
    cols = ["variant_key", "gene", "pos", "ref_aa", "alt_aa", "label", "in_clinvar_labeled",
            "in_clinvar_vus", "category", "subdomain", "mave_score", "mave_error"]
    out[cols].to_csv(f"{a.out_dir}/chek2_variants.csv", index=False)
    print(f"\nkept {len(out)} variants ({int(out['label'].sum())} loss-of-function, prevalence {out['label'].mean():.3f}) "
          f"covering {out[['pos', 'ref_aa', 'alt_aa']].drop_duplicates().shape[0]} protein changes")
    print(f"ClinVar high-review labeled: {int(out['in_clinvar_labeled'].sum())}; ClinVar VUS: {int(out['in_clinvar_vus'].sum())}")
    ov = out[out["in_clinvar_labeled"] == 1]
    if len(ov):
        cl = pd.read_csv(a.labeled).set_index("variant_key")["label"]
        agree = (ov.set_index("variant_key")["label"] == cl.reindex(ov["variant_key"])).mean()
        print(f"agreement between functional label and ClinVar label on the overlap: {agree:.3f} (n={len(ov)})")
    print(f"Wrote {a.out_dir}/chek2_variants.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s5", required=True)
    ap.add_argument("--s6", required=True)
    ap.add_argument("--dbnsfp", required=True)
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--vus", required=True)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--quality", choices=["hiq", "scored"], default="hiq")
    ap.add_argument("--cutoff", type=float, default=0.5)
    main(ap.parse_args())
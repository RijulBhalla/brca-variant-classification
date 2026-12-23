"""Prepare the PALB2 site-saturation functional screen (Boonen et al., Nature Communications 17:775 (2026),
doi 10.1038/s41467-025-67252-z; PARPi-sensitivity depletion screen in Palb2-knockout mouse ES cells, coiled-coil
and WD40 domains) as a fourth functional test set. Licence CC BY-NC-ND 4.0: do not redistribute derived tables.

Input
  --sheet   Supplementary Data 1 (41467_2025_67252_MOESM3_ESM.xlsx), sheet 'Suppl. Data 1'. The real header is
            the fourth row (header=3). Columns used: 'Protein variant (one letter code)', 'Variant type',
            'Functional classification', 'Depletion score', 's.e.m.', 'Library'.
            The sheet lists amino-acid changes only (no nucleotide change for missense variants).
  --dbnsfp  dbNSFP rows for the PALB2 region (every SNV), from
              python src\\fetch_dbnsfp.py --url "%DBNSFP_URL%" --tbi data\\raw\\dbNSFP5.4a_grch38.gz.tbi ^
                  --region 16:23600000-23645000 --gene PALB2 --out data\\dbnsfp_palb2_region.tsv
            A protein change is kept only if some SNV in this file produces it (dbNSFP has rows for SNVs
            only). The numbering check below compares the sheet's reference residues with dbNSFP's.

  python src\\prepare_palb2.py --sheet data\\raw\\41467_2025_67252_MOESM3_ESM.xlsx ^
      --dbnsfp data\\dbnsfp_palb2_region.tsv --labeled data\\labeled.csv --vus data\\vus.csv --out-dir data
Then annotate with the existing scripts:
  python src\\fetch_dbnsfp.py --url "%DBNSFP_URL%" --tbi data\\raw\\dbNSFP5.4a_grch38.gz.tbi ^
      --variants data\\palb2_variants.csv --out data\\dbnsfp_palb2_raw.tsv
  python src\\prepare_annotations.py --raw data\\dbnsfp_palb2_raw.tsv --variants data\\palb2_variants.csv ^
      --out data\\annotations_palb2.csv

Labels (missense only; the model never sees the functional scores; fixed in docs/analysis_plan.md before the run):
  Damaging -> 1 (loss of function); Functional -> 0; Intermediate is dropped.
Output columns follow prepare_chek2.py: variant_key, gene, pos, ref_aa, alt_aa, label, in_clinvar_labeled,
  in_clinvar_vus, category, subdomain (CC or WD40), mave_score (depletion score), mave_error (s.e.m.)."""

import argparse
import os

import pandas as pd

ONE2THREE = dict(A="Ala", R="Arg", N="Asn", D="Asp", C="Cys", Q="Gln", E="Glu", G="Gly", H="His",
                 I="Ile", L="Leu", K="Lys", M="Met", F="Phe", P="Pro", S="Ser", T="Thr", W="Trp",
                 Y="Tyr", V="Val")
CLASS_LABEL = {"Damaging": 1, "Functional": 0}      # Intermediate is dropped


def load_sheet(path):
    d = pd.read_excel(path, header=3)
    d.columns = [str(c).replace("\n", " ").replace("  ", " ").strip() for c in d.columns]
    need = ["Protein variant (one letter code)", "Variant type", "Functional classification", "Depletion score",
            "s.e.m.", "Library"]
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise SystemExit(f"{path} lacks columns {miss}; found {list(d.columns)[:12]}")
    n0 = len(d)
    d = d[d["Variant type"].astype(str) == "Missense"].copy()
    p = d["Protein variant (one letter code)"].astype(str).str.extract(r"^([A-Z])(\d+)([A-Z])$")
    d = d[p.notna().all(axis=1)].copy()
    d["ref1"], d["pos"], d["alt1"] = p[0], p[1].astype(int), p[2]
    d["aaChange"] = d["ref1"] + d["pos"].astype(str) + d["alt1"]
    d = d[d["Depletion score"].notna() & d["Functional classification"].notna()]
    print(f"sheet: {n0} rows; {len(d)} scored missense; classes: {d['Functional classification'].value_counts().to_dict()}")
    dup = d["aaChange"].duplicated(keep=False)
    if dup.any():
        print(f"WARNING: {int(d.loc[dup, 'aaChange'].nunique())} protein changes appear more than once; keeping the first")
        d = d.drop_duplicates("aaChange")
    d["Library"] = d["Library"].astype(str)
    d["subdomain"] = d["Library"].map(lambda s: "CC" if s.startswith("CC") else "WD40" if s.startswith("WD40") else s)
    return d


def _plist(v, n):
    p = str(v).split(";")
    return p * n if len(p) == 1 else p


def load_dbnsfp(path):
    """One row per (variant_key, aaChange) on the canonical transcript, plus a table of residues for the check."""
    d = pd.read_csv(path, sep="\t", dtype=str)
    need = ["variant_key", "aaref", "aaalt", "aapos"]
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise SystemExit(f"{path} lacks columns {miss}; re-run fetch_dbnsfp.py --region (found {list(d.columns)[:12]})")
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
                rows.append((r["variant_key"], ar[i], int(ap[i]), aa[i]))
    out = pd.DataFrame(rows, columns=["variant_key", "aaref", "pos", "aaalt"]).drop_duplicates()
    out["aaChange"] = out["aaref"] + out["pos"].astype(str) + out["aaalt"]
    print(f"dbNSFP region file: {len(d)} rows, {out['aaChange'].nunique()} distinct protein changes")
    if use_canon:
        print(f"canonical transcript found in {n_canon} of {len(d)} rows; transcript(s) used: "
              f"{', '.join(f'{t} ({c})' for t, c in sorted(tx_used.items(), key=lambda x: -x[1])[:3])}")
        if n_canon < 0.8 * len(d):
            print("WARNING: the canonical/MANE transcript is missing in over 20% of rows; check the region file.")
    return out


def main(a):
    os.makedirs(a.out_dir, exist_ok=True)
    sc = load_sheet(a.sheet)
    db = load_dbnsfp(a.dbnsfp)

    # numbering check: for residues present in both, the reference amino acid must agree
    ref_db = db.drop_duplicates("pos").set_index("pos")["aaref"]
    ref_sh = sc.drop_duplicates("pos").set_index("pos")["ref1"]
    both = ref_sh.index.intersection(ref_db.index)
    agree = float((ref_sh.loc[both] == ref_db.loc[both]).mean()) if len(both) else 0.0
    print(f"numbering check: reference residue agrees at {agree:.3f} of {len(both)} shared positions "
          f"(expected 1.000 for NM_024675.4 / NP_078951.2)")
    if agree < 0.98:
        raise SystemExit("Reference residues disagree with dbNSFP: wrong transcript or region file. Not writing output.")

    d = sc.merge(db[["aaChange", "variant_key"]].drop_duplicates(), on="aaChange", how="inner")
    n_sc, n_snv = sc["aaChange"].nunique(), d["aaChange"].nunique()
    print(f"{n_snv} of {n_sc} scored missense changes ({n_snv / max(n_sc, 1):.1%}) are reachable by a single-nucleotide "
          f"change ({len(d)} variant_keys; {int(d.groupby('aaChange')['variant_key'].nunique().gt(1).sum())} changes "
          "reachable by more than one SNV)")
    print("classes among reachable changes:", d.drop_duplicates('aaChange')['Functional classification'].value_counts().to_dict())
    d = d[d["Functional classification"].isin(CLASS_LABEL)].copy()
    d["label"] = d["Functional classification"].map(CLASS_LABEL).astype(int)
    out = pd.DataFrame({
        "variant_key": d["variant_key"], "gene": "PALB2", "pos": d["pos"],
        "ref_aa": d["ref1"].map(ONE2THREE), "alt_aa": d["alt1"].map(ONE2THREE), "label": d["label"],
        "category": d["Functional classification"].str.lower(), "subdomain": d["subdomain"],
        "mave_score": d["Depletion score"], "mave_error": d["s.e.m."]})
    out = out.drop_duplicates("variant_key")
    lab = set(pd.read_csv(a.labeled, usecols=["variant_key"])["variant_key"])
    vus = set(pd.read_csv(a.vus, usecols=["variant_key"])["variant_key"])
    out["in_clinvar_labeled"] = out["variant_key"].isin(lab).astype(int)
    out["in_clinvar_vus"] = out["variant_key"].isin(vus).astype(int)
    cols = ["variant_key", "gene", "pos", "ref_aa", "alt_aa", "label", "in_clinvar_labeled",
            "in_clinvar_vus", "category", "subdomain", "mave_score", "mave_error"]
    out[cols].to_csv(f"{a.out_dir}/palb2_variants.csv", index=False)
    print(f"\nkept {len(out)} variants ({int(out['label'].sum())} loss-of-function, prevalence {out['label'].mean():.3f}) "
          f"covering {out[['pos', 'ref_aa', 'alt_aa']].drop_duplicates().shape[0]} protein changes; "
          f"by domain: {out['subdomain'].value_counts().to_dict()}")
    print(f"ClinVar high-review labeled: {int(out['in_clinvar_labeled'].sum())}; ClinVar VUS: {int(out['in_clinvar_vus'].sum())}")
    ov = out[out["in_clinvar_labeled"] == 1]
    if len(ov):
        cl = pd.read_csv(a.labeled).set_index("variant_key")["label"]
        agr = (ov.set_index("variant_key")["label"] == cl.reindex(ov["variant_key"])).mean()
        print(f"agreement between functional label and ClinVar label on the overlap: {agr:.3f} (n={len(ov)})")
    print(f"Wrote {a.out_dir}/palb2_variants.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--dbnsfp", required=True)
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--vus", required=True)
    ap.add_argument("--out-dir", default="data")
    main(ap.parse_args())
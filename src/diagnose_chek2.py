"""Explain why prepare_chek2.py kept fewer single-nucleotide CHEK2 variants than expected.

  python src\\diagnose_chek2.py --s5 data\\raw\\mmc2.csv --s6 data\\raw\\mmc3.csv --dbnsfp data\\dbnsfp_chek2_region.tsv

For every single-nucleotide missense change in S6 (restricted to the HiQ set in S5) it reports whether the
dbNSFP region file (a) has the same protein change AND the same nucleotide change, (b) has the protein change
but with other nucleotides, or (c) lacks the protein change entirely; where the misses sit along the protein;
and what the dbNSFP transcripts look like. Read-only: writes nothing."""

import argparse
import re

import pandas as pd

COMP = str.maketrans("ACGT", "TGCA")


def main(a):
    s5 = pd.read_csv(a.s5)
    s5 = s5[(s5["type"] == "missense") & s5["score"].notna()]
    hiq = s5[(s5["Filter_CI"].astype(str).str.upper() != "TRUE") &
             (s5["Filter_Hypercomplement"].astype(str).str.upper() != "TRUE")]
    s6 = pd.read_csv(a.s6)
    s6 = s6[s6["type"] == "missense"].copy()
    s6 = s6[s6["codonChange"].astype(str).str.match(r"^[ACGT]{3}\d+[ACGT]{3}$")]
    s6 = s6[s6["codonChange"].map(lambda x: sum(i != j for i, j in zip(x[:3], x[-3:]))) == 1]
    m = s6["hgvsc"].astype(str).str.extract(r"^c\.(\d+)([ACGT])>([ACGT])$")
    s6 = s6[m.notna().all(axis=1)].copy()
    s6["cpos"], s6["cref"], s6["calt"] = m[0].astype(int), m[1], m[2]
    s6 = s6[s6["aaChange"].isin(set(hiq["aaChange"]))].drop_duplicates(["aaChange", "cpos", "cref", "calt"])
    s6["aapos"] = s6["aaChange"].str.extract(r"(\d+)")[0].astype(int)

    d = pd.read_csv(a.dbnsfp, sep="\t", dtype=str)
    k = d["variant_key"].str.split(":", expand=True)
    d["gref"], d["galt"] = k[2], k[3]
    rows = []
    for r in d.itertuples(index=False):
        ar, aa, ap = (str(x).split(";") for x in (r.aaref, r.aaalt, r.aapos))
        tx = str(getattr(r, "Ensembl_transcriptid", "")).split(";")
        for i, (x, y, z) in enumerate(zip(ar, aa, ap)):
            if z.lstrip("-").isdigit():
                rows.append((f"{x}{int(z)}{y}", r.gref, r.galt, tx[i] if i < len(tx) else ""))
    db = pd.DataFrame(rows, columns=["aaChange", "gref", "galt", "tx"]).drop_duplicates()
    print(f"S6 HiQ single-nucleotide changes: {len(s6)} ({s6['aaChange'].nunique()} protein changes)")
    print(f"dbNSFP region file: {len(d)} rows; {db['aaChange'].nunique()} protein changes; "
          f"{db['tx'].nunique()} distinct transcript ids")

    j = s6.merge(db, on="aaChange", how="left")
    j["has_aa"] = j["gref"].notna()
    j["nt_ok"] = (j["gref"] == j["cref"].map(lambda x: x.translate(COMP))) & \
                 (j["galt"] == j["calt"].map(lambda x: x.translate(COMP)))
    per = j.groupby(["aaChange", "cpos", "cref", "calt"]).agg(has_aa=("has_aa", "max"), nt_ok=("nt_ok", "max")).reset_index()
    per["status"] = "matched"
    per.loc[per["has_aa"] & ~per["nt_ok"], "status"] = "protein change present, nucleotides differ"
    per.loc[~per["has_aa"], "status"] = "protein change absent from dbNSFP"
    print("\nOutcome per S6 SNV:")
    print(per["status"].value_counts().to_string())

    per["aapos"] = per["aaChange"].str.extract(r"(\d+)")[0].astype(int)
    per["bin"] = (per["aapos"] - 1) // 50 * 50 + 1
    t = per.pivot_table(index="bin", columns="status", values="aaChange", aggfunc="count", fill_value=0)
    t["frac_matched"] = (t.get("matched", 0) / t.sum(axis=1)).round(2)
    print("\nBy protein position (bins of 50 residues):")
    print(t.to_string())

    print("\nTranscripts seen in the dbNSFP region file (rows per transcript id):")
    print(db["tx"].value_counts().head(8).to_string())
    bad = per[per["status"] == "protein change present, nucleotides differ"].head(8)
    if len(bad):
        print("\nExamples where the protein change exists but the nucleotides differ (S6 coding-strand vs dbNSFP genomic):")
        for r in bad.itertuples():
            print(f"  {r.aaChange}: S6 c.{r.cpos}{r.cref}>{r.calt}; dbNSFP has",
                  db[db['aaChange'] == r.aaChange][["gref", "galt", "tx"]].values.tolist()[:3])
    ab = per[per["status"] == "protein change absent from dbNSFP"].head(8)
    if len(ab):
        print("\nExamples absent from dbNSFP:", ", ".join(ab["aaChange"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s5", required=True)
    ap.add_argument("--s6", required=True)
    ap.add_argument("--dbnsfp", required=True)
    main(ap.parse_args())
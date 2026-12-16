"""Second CHEK2 diagnostic: is dbNSFP's protein numbering shifted relative to the CHK2 paper's (S5/S6)?

  python src\\peek_chek2.py --s5 data\\raw\\mmc2.csv --s6 data\\raw\\mmc3.csv --dbnsfp data\\dbnsfp_chek2_region.tsv

Prints (1) per transcript: rows and protein-position range, (2) the raw dbNSFP rows that mention residues 300-302,
(3) for S6 changes missing from dbNSFP, the residue shift k (dbNSFP position = S6 position + k) that explains most of
them in each 50-residue bin. Read-only."""

import argparse

import pandas as pd

COMP = str.maketrans("ACGT", "TGCA")


def main(a):
    d = pd.read_csv(a.dbnsfp, sep="\t", dtype=str)
    k = d["variant_key"].str.split(":", expand=True)
    d["gpos"], d["gref"], d["galt"] = k[1].astype(int), k[2], k[3]
    rows = []
    for r in d.itertuples(index=False):
        ar, aa, ap = (str(x).split(";") for x in (r.aaref, r.aaalt, r.aapos))
        tx = str(r.Ensembl_transcriptid).split(";")
        for i, (x, y, z) in enumerate(zip(ar, aa, ap)):
            if z.lstrip("-").isdigit():
                rows.append((r.gpos, r.gref, r.galt, x, y, int(z), tx[i] if i < len(tx) else "?"))
    db = pd.DataFrame(rows, columns=["gpos", "gref", "galt", "aaref", "aaalt", "aapos", "tx"]).drop_duplicates()

    print("(1) per transcript (top 12 by rows): rows, distinct SNVs, min/max protein position")
    g = db.groupby("tx").agg(rows=("gpos", "size"), snvs=("gpos", "nunique"), lo=("aapos", "min"), hi=("aapos", "max"))
    print(g.sort_values("rows", ascending=False).head(12).to_string())

    print("\n(2) raw dbNSFP rows mentioning residues 300-302 (first 12):")
    hit = d[d["aapos"].astype(str).str.contains(r"(?:^|;)(?:300|301|302)(?:;|$)")]
    print(f"{len(hit)} rows")
    cols = [c for c in ["variant_key", "aaref", "aaalt", "aapos", "Ensembl_transcriptid", "MANE", "Ensembl_canonical"] if c in d.columns]
    print(hit[cols].head(12).to_string(index=False))

    s5 = pd.read_csv(a.s5)
    s5 = s5[(s5["type"] == "missense") & s5["score"].notna()]
    s6 = pd.read_csv(a.s6)
    s6 = s6[s6["type"] == "missense"]
    s6 = s6[s6["codonChange"].astype(str).str.match(r"^[ACGT]{3}\d+[ACGT]{3}$")]
    s6 = s6[s6["codonChange"].map(lambda x: sum(i != j for i, j in zip(x[:3], x[-3:]))) == 1]
    have = set(db["aaref"] + db["aapos"].astype(str) + db["aaalt"])
    s = s6[s6["aaChange"].isin(set(s5["aaChange"]))].drop_duplicates("aaChange").copy()
    s = s[~s["aaChange"].isin(have)]
    s["ref"], s["pos"], s["alt"] = s["aaChange"].str[0], s["aaChange"].str[1:-1].astype(int), s["aaChange"].str[-1]
    print(f"\n(3) {len(s)} S6 protein changes not in dbNSFP as numbered. Best constant shift per 50-residue bin:")
    print("bin   n_missing   best_k   n_explained_by_k")
    for b, grp in s.groupby((s["pos"] - 1) // 50 * 50 + 1):
        best = (0, 0)
        for kk in range(-60, 61):
            if kk == 0:
                continue
            n = sum((r + str(p + kk) + al) in have for r, p, al in zip(grp["ref"], grp["pos"], grp["alt"]))
            best = max(best, (n, kk))
        print(f"{b:4d}  {len(grp):8d}  {best[1]:7d}  {best[0]:10d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s5", required=True)
    ap.add_argument("--s6", required=True)
    ap.add_argument("--dbnsfp", required=True)
    main(ap.parse_args())
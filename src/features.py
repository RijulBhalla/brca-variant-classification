"""Step 2: features. Start with substitution-only features that need no external data,
then merge gnomAD/dbNSFP annotations from a CSV you prepare yourself."""
import numpy as np
import pandas as pd

# Kyte-Doolittle hydropathy, side-chain volume (A^3, Zamyatnin), charge at pH 7
HYD = dict(Ala=1.8, Arg=-4.5, Asn=-3.5, Asp=-3.5, Cys=2.5, Gln=-3.5, Glu=-3.5, Gly=-0.4,
           His=-3.2, Ile=4.5, Leu=3.8, Lys=-3.9, Met=1.9, Phe=2.8, Pro=-1.6, Ser=-0.8,
           Thr=-0.7, Trp=-0.9, Tyr=-1.3, Val=4.2)
VOL = dict(Ala=88.6, Arg=173.4, Asn=114.1, Asp=111.1, Cys=108.5, Gln=143.8, Glu=138.4,
           Gly=60.1, His=153.2, Ile=166.7, Leu=166.7, Lys=168.6, Met=162.9, Phe=189.9,
           Pro=112.7, Ser=89.0, Thr=116.1, Trp=227.8, Tyr=193.6, Val=140.0)
CHG = dict(Lys=1, Arg=1, Asp=-1, Glu=-1, His=0.1)
AROMATIC = {"Phe", "Trp", "Tyr", "His"}
THREE_TO_ONE = dict(Ala="A", Arg="R", Asn="N", Asp="D", Cys="C", Gln="Q", Glu="E", Gly="G",
                    His="H", Ile="I", Leu="L", Lys="K", Met="M", Phe="F", Pro="P", Ser="S",
                    Thr="T", Trp="W", Tyr="Y", Val="V")


def _blosum():
    try: # optional dependency: pip install biopython
        from Bio.Align import substitution_matrices
        return substitution_matrices.load("BLOSUM62")
    except Exception:
        return None


def substitution_features(df, include_position=False):
    """Features computed only from the amino-acid change. Gene identity and absolute
    position are NOT included by default: they cannot transfer to an unseen gene
    (leave-one-gene-out). Use include_position=True only for within-gene region splits."""
    r, a = df["ref_aa"], df["alt_aa"]
    X = pd.DataFrame(index=df.index)
    X["d_hyd"] = a.map(HYD) - r.map(HYD)
    X["abs_d_hyd"] = X["d_hyd"].abs()
    X["d_vol"] = a.map(VOL) - r.map(VOL)
    X["abs_d_vol"] = X["d_vol"].abs()
    X["d_charge"] = a.map(lambda x: CHG.get(x, 0)) - r.map(lambda x: CHG.get(x, 0))
    X["abs_d_charge"] = X["d_charge"].abs()
    X["to_pro"] = (a == "Pro").astype(int)
    X["from_pro"] = (r == "Pro").astype(int)
    X["to_gly"] = (a == "Gly").astype(int)
    X["from_gly"] = (r == "Gly").astype(int)
    X["to_cys"] = (a == "Cys").astype(int)
    X["from_cys"] = (r == "Cys").astype(int)
    X["aromatic_change"] = (r.isin(AROMATIC) != a.isin(AROMATIC)).astype(int)
    M = _blosum()
    if M is not None:
        X["blosum62"] = [M[THREE_TO_ONE[x]][THREE_TO_ONE[y]] for x, y in zip(r, a)]
    if include_position:
        X["pos"] = df["pos"].astype(float)
    X = X.replace([float("inf"), float("-inf")], float("nan"))
    unknown = X.isna().all(axis=0)
    if unknown.any():
        print("WARNING: all-NaN feature columns (unknown amino-acid codes?):", list(X.columns[unknown]))
    return X


def merge_annotations(df, annotation_csv, cols, drop_published_predictors=True):
    """Left-join annotations prepared from gnomAD / dbNSFP / VEP.
    The CSV must have a `variant_key` column (chrom:pos:ref:alt, GRCh38, same format as
    curate_clinvar.py) plus the feature columns you list in `cols`.
    Keep published predictors (REVEL, AlphaMissense) in a separate list so you can run
    feature setting (a) without them and (b) with them (see proposal Section 3)."""
    ann = pd.read_csv(annotation_csv)
    # gnomAD/dbNSFP often write chromosomes as "chr17"; ClinVar uses "17"
    ann["variant_key"] = ann["variant_key"].astype(str).str.replace(r"^chr", "", regex=True)
    ann = ann.drop_duplicates("variant_key")
    return df[["variant_key"]].merge(ann[["variant_key"] + list(cols)], on="variant_key", how="left")[list(cols)].set_index(df.index)
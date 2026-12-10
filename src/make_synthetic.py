"""Writes a FAKE variant_summary-style file so you can smoke-test the pipeline before
downloading ClinVar. Not real data: labels are random functions of the substitution.
It mimics the format wrinkles described in the ClinVar README: GRCh37+GRCh38 lines per allele,
rows with EITHER VCF-style OR Start/Reference columns, multi-gene GeneSymbol lists,
semicolon-separated classifications, somatic rows, and 'clinvar:' VariationIDs."""

import gzip
import numpy as np
from features import HYD, VOL

rng = np.random.default_rng(0)
aas = list(HYD)
genes = ["BRCA1", "BRCA2", "PALB2", "ATM", "CHEK2"]
cols = ["#AlleleID", "Type", "Name", "GeneID", "GeneSymbol", "ClinicalSignificance", "OriginSimple",
        "Assembly", "Chromosome", "Start", "Stop", "ReferenceAllele", "AlternateAllele",
        "ReviewStatus", "VariationID", "PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF"]
review = ["criteria provided, multiple submitters, no conflicts", "reviewed by expert panel",
          "criteria provided, single submitter"]
NA = "na"
with gzip.open("fake_variant_summary.txt.gz", "wt") as f:
    f.write("\t".join(cols) + "\n")
    for i in range(3000):
        g = genes[i % 5]; r, a = rng.choice(aas, 2, replace=False); pos = int(rng.integers(1, 2000))
        score = abs(HYD[r] - HYD[a]) / 5 + abs(VOL[r] - VOL[a]) / 100 + rng.normal(0, 0.5)
        sig = "Pathogenic" if score > 1.0 else ("Benign" if score < 0.6 else "Uncertain significance")
        if rng.random() < 0.03 and sig != "Uncertain significance":
            sig += "; risk factor" # multi-valued classification
        name = f"NM_000000.1({g}):c.{pos*3}A>G (p.{r}{pos}{a})"
        sym, gid = (g, 672) if rng.random() > 0.03 else (f"{g},NBR2", -1)   # multi-gene overlap
        origin = rng.choice(["germline", "somatic", "unknown"], p=[0.94, 0.03, 0.03])
        vid = str(100000 + i) if rng.random() > 0.05 else f"clinvar:{100000 + i}"
        gpos = 1000 + i
        u = rng.random()
        if u < 0.05: # right-shifted columns only (VCF-style columns empty)
            vcf = [NA, NA, NA]; rs = [gpos, "A", "G"]
        elif u < 0.07:      # no usable position at all
            vcf = [NA, NA, NA]; rs = [NA, NA, NA]
        else:               # VCF-style columns only
            vcf = [gpos, "A", "G"]; rs = [NA, NA, NA]
        rv = rng.choice(review, p=[0.6, 0.1, 0.3])
        for asm in ["GRCh38", "GRCh37"]:
            if asm == "GRCh37" and rng.random() > 0.7:
                continue # not every allele has a GRCh37 line
            f.write("\t".join(map(str, [i, "single nucleotide variant", name, gid, sym, sig, origin,
                                        asm, "17", rs[0], rs[0], rs[1], rs[2], rv, vid,
                                        *vcf])) + "\n")
print("wrote fake_variant_summary.txt.gz")
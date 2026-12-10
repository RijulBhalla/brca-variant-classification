"""List the column names in your dbNSFP file by reading only its header (one small range request).

Usage:
  python list_dbnsfp_columns.py --url "<link>/dbNSFP5.4a_grch38.gz" --out dbnsfp_columns.txt

Prints the columns that look like variant-effect scores, gene constraint, domains or structure, grouped by
keyword, and writes ALL column names to --out. Paste the printed output back. (--file reads a local .gz instead.)
The link stays on your machine; this script does not print or store it."""
import argparse
import urllib.request
import zlib

KEYWORDS = ["ESM1v", "ESM1b", "EVE", "PrimateAI", "MetaRNN", "MetaSVM", "MetaLR", "BayesDel", "CADD", "VARITY",
            "ClinPred", "MutPred", "DEOGEN", "LIST-S2", "MVP", "M-CAP", "PROVEAN", "SIFT", "Polyphen", "FATHMM",
            "AlphaMissense", "REVEL", "LRT", "MutationTaster", "MutationAssessor", "pLI", "pRec", "LoF", "missense_z",
            "constraint", "gnomAD", "Interpro", "domain", "pLDDT", "RSA", "structure", "ClinVar", "rankscore"]


def header_from_bytes(raw):
    d, out = zlib.decompressobj(31), b""
    while raw and b"\n" not in out:
        out += d.decompress(raw)
        raw = d.unused_data
        if raw:
            d = zlib.decompressobj(31)
    return out.split(b"\n")[0].decode().lstrip("#").split("\t")


def main(a):
    if a.file:
        raw = open(a.file, "rb").read(1 << 20)
    else:
        req = urllib.request.Request(a.url, headers={"Range": f"bytes=0-{(1 << 20) - 1}", "User-Agent": "fetch_dbnsfp/1.0"})
        raw = urllib.request.urlopen(req, timeout=60).read()
    cols = header_from_bytes(raw)
    open(a.out, "w").write("\n".join(cols) + "\n")
    print(f"{len(cols)} columns; all names written to {a.out}\n")
    shown = set()
    for k in KEYWORDS:
        hits = [c for c in cols if k.lower() in c.lower() and c not in shown and
                (a.rankscores or "rankscore" not in c.lower())]
        if hits:
            shown.update(hits)
            print(f"[{k}] " + ", ".join(hits[:12]) + (f" ... (+{len(hits) - 12})" if len(hits) > 12 else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url"); ap.add_argument("--file")
    ap.add_argument("--out", default="dbnsfp_columns.txt")
    ap.add_argument("--rankscores", action="store_true", help="also list *_rankscore columns")
    a = ap.parse_args()
    if not (a.url or a.file):
        ap.error("give --url or --file")
    main(a)
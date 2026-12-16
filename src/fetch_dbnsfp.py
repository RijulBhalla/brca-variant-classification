"""Fetch dbNSFP rows for YOUR variants from the big BGZF file without downloading it.

How it works: the small .tbi index says which compressed blocks of dbNSFP5.4a_grch38.gz hold
each genomic region. We request only those byte ranges over HTTPS (HTTP Range requests),
decompress them, and keep the rows matching your variant_keys. Pure Python (no pysam/tabix).

Step 1 - look at the columns (downloads ~one small block):
    python src/fetch_dbnsfp.py --url "%DBNSFP_URL%" ^
        --tbi data/raw/dbNSFP5.4a_grch38.gz.tbi --list-columns
    (add  --grep revel  to filter the list)
Step 2 - fetch rows for the variants in labeled.csv (+ vus.csv):
    python src/fetch_dbnsfp.py --url "%DBNSFP_URL%" --tbi data/raw/dbNSFP5.4a_grch38.gz.tbi ^
        --variants data/labeled.csv data/vus.csv --out dbnsfp_raw.tsv

Region mode (no variant list; used to build an external set whose genomic keys are not known yet):
    python src/fetch_dbnsfp.py --url "%DBNSFP_URL%" --tbi data/raw/dbNSFP5.4a_grch38.gz.tbi ^
        --region 22:28687000-28745000 --gene CHEK2 --out data/dbnsfp_chek2_region.tsv
    keeps EVERY dbNSFP row in the region (optionally only rows whose genename lists --gene).

Safety: if the server ignores Range requests (answers 200 instead of 206) the script stops
immediately instead of letting a ~50 GB download start. Do not paste your private link into
reports or repositories. ClinVar-derived dbNSFP columns are excluded (label leakage).
"""

import argparse
import csv
import fnmatch
import gzip
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from collections import defaultdict

import pandas as pd

# Columns to keep, using the real dbNSFP 5.4a header names (case-insensitive, '*' allowed).
# prepare_annotations.py needs ALL of these groups. ClinVar-derived columns are never kept.
TRANSCRIPT_COLS = ["aaref", "aaalt", "aapos", "genename", "Ensembl_transcriptid", "Ensembl_proteinid",
                   "MANE", "Ensembl_canonical"]
CONSERVATION_COLS = ["phyloP100way_vertebrate", "phyloP470way_mammalian", "phyloP17way_primate",
                     "phastCons100way_vertebrate", "phastCons470way_mammalian", "phastCons17way_primate",
                     "GERP++_RS", "GERP_92_mammals"]
FREQUENCY_COLS = ["gnomAD4.1_joint_AF", "gnomAD4.1_joint_POPMAX_AF", "dbNSFP_POPMAX_AF"]
PREDICTOR_COLS = ["REVEL_score", "AlphaMissense_score", "ESM1b_score"]
DEFAULT_COLS = TRANSCRIPT_COLS + CONSERVATION_COLS + FREQUENCY_COLS + PREDICTOR_COLS
ESSENTIAL = {"chr": ["chr"], "pos": ["pos(1-based)", "pos"], "ref": ["ref"], "alt": ["alt"]}


class RangeNotSupported(RuntimeError):
    pass


class Source:
    """Byte-range reader for an http(s) URL or a local file (used for testing)."""
    def __init__(self, loc):
        self.loc, self.http = loc, loc.lower().startswith(("http://", "https://"))
        self.n_requests = self.n_bytes = 0

    def read(self, start, length):
        if not self.http:
            with open(self.loc, "rb") as f:
                f.seek(start)
                data = f.read(length)
        else:
            hdr = {"Range": f"bytes={start}-{start + length - 1}", "User-Agent": "fetch_dbnsfp/1.0"}
            err = None
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(urllib.request.Request(self.loc, headers=hdr),
                                                timeout=120) as r:
                        if r.status != 206:
                            raise RangeNotSupported(
                                f"Server answered HTTP {r.status} instead of 206 Partial Content: it ignores "
                                "Range requests. Stopped before downloading anything large. Use the full "
                                "download instead (Option A).")
                        data = r.read()
                    break
                except RangeNotSupported:
                    raise
                except urllib.error.HTTPError as e:
                    if 400 <= e.code < 500:
                        raise RuntimeError(f"HTTP {e.code} from server (expired or mistyped link?)") from e
                    err = e
                except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                    err = e
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"Download failed after retries: {err}")
        self.n_requests += 1
        self.n_bytes += len(data)
        return data


def read_blocks(data, c0, c1, strict=True):
    """Decompress consecutive BGZF blocks starting at file offset c0 (data[0]) through the block
    that starts at offset c1. Returns list of decompressed byte strings."""
    pos, blocks = 0, []
    while pos + 18 <= len(data) and c0 + pos <= c1:
        if data[pos:pos + 2] != b"\x1f\x8b":
            raise RuntimeError("Not a BGZF block where expected (bad index or wrong file?)")
        xlen = struct.unpack_from("<H", data, pos + 10)[0]
        p, end_x, bsize = pos + 12, pos + 12 + xlen, None
        while p + 4 <= end_x:
            slen = struct.unpack_from("<H", data, p + 2)[0]
            if data[p] == 66 and data[p + 1] == 67:
                bsize = struct.unpack_from("<H", data, p + 4)[0] + 1
            p += 4 + slen
        if bsize is None:
            raise RuntimeError("Missing BGZF size field")
        if pos + bsize > len(data):
            if strict:
                raise RuntimeError("Truncated BGZF block")
            break
        blocks.append(zlib.decompress(data[pos:pos + bsize], 31))
        pos += bsize
    return blocks


def reg2bins(beg, end):
    end -= 1
    bins = [0]
    for shift, t in ((26, 1), (23, 9), (20, 73), (17, 585), (14, 4681)):
        bins.extend(range(t + (beg >> shift), t + (end >> shift) + 1))
    return bins


class Tabix:
    def __init__(self, path):
        raw = gzip.open(path, "rb").read()
        if raw[:4] != b"TBI\x01":
            raise RuntimeError(f"{path} is not a tabix (.tbi) index")
        n_ref, fmt, self.col_seq, self.col_beg, self.col_end, meta, skip, l_nm = struct.unpack_from("<8i", raw, 4)
        off = 36
        self.names = [n.decode() for n in raw[off:off + l_nm].split(b"\x00")[:n_ref]]
        off += l_nm
        self.index = []
        for _ in range(n_ref):
            n_bin = struct.unpack_from("<i", raw, off)[0]; off += 4
            bins = {}
            for _ in range(n_bin):
                b, n_chunk = struct.unpack_from("<Ii", raw, off); off += 8
                ch = struct.unpack_from(f"<{2 * n_chunk}Q", raw, off); off += 16 * n_chunk
                bins[b] = list(zip(ch[0::2], ch[1::2]))
            n_intv = struct.unpack_from("<i", raw, off)[0]; off += 4
            ioff = struct.unpack_from(f"<{n_intv}Q", raw, off); off += 8 * n_intv
            self.index.append((bins, ioff))

    def seq_name(self, chrom):
        for cand in (chrom, "chr" + chrom, chrom[3:] if chrom.startswith("chr") else chrom):
            if cand in self.names:
                return cand
        raise KeyError(f"chromosome {chrom} not in index (index has {self.names[:8]}...)")

    def chunks(self, name, start1, end1):
        bins, ioff = self.index[self.names.index(name)]
        beg, end = start1 - 1, end1
        minoff = ioff[min(beg >> 14, len(ioff) - 1)] if len(ioff) else 0
        got = sorted(c for b in reg2bins(beg, end) for c in bins.get(b, []) if c[1] > minoff)
        merged = []
        for c in got:
            if merged and (c[0] <= merged[-1][1] or (c[0] >> 16) <= (merged[-1][1] >> 16)):
                merged[-1] = (merged[-1][0], max(merged[-1][1], c[1]))
            else:
                merged.append(c)
        return merged


def fetch_lines(src, tbx, chrom, start, end):
    """All raw text lines of the file whose position index overlaps chrom:start-end (1-based)."""
    lines = []
    for vbeg, vend in tbx.chunks(tbx.seq_name(chrom), start, end):
        c0, c1 = vbeg >> 16, vend >> 16
        data = src.read(c0, (c1 - c0) + 65536)       # +64 KB: a BGZF block is at most 64 KB
        blocks = read_blocks(data, c0, c1)
        u = b"".join(blocks)
        s = vbeg & 0xFFFF
        e = sum(len(b) for b in blocks[:-1]) + (vend & 0xFFFF)
        lines += [x for x in u[s:e].decode("utf-8", "replace").split("\n") if x]
    return lines


def read_header(src):
    data = src.read(0, 262144)
    text = b"".join(read_blocks(data, 0, 10 ** 12, strict=False)).decode("utf-8", "replace")
    header = None
    for line in text.split("\n"):
        if not line.startswith("#"):
            break
        header = line
    if header is None:
        raise RuntimeError("Could not find the '#' header line in the first 256 KB")
    return header.split("\t")


def find_col(names, patterns):
    norm = [n.lstrip("#").lower() for n in names]
    for pat in patterns:
        for i, n in enumerate(norm):
            if fnmatch.fnmatch(n, pat.lower()):
                return i
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="private link to dbNSFP5.4a_grch38.gz (or a local path)")
    ap.add_argument("--tbi", required=True, help="local path to dbNSFP5.4a_grch38.gz.tbi")
    ap.add_argument("--list-columns", action="store_true")
    ap.add_argument("--grep", default="", help="with --list-columns: only names containing this text")
    ap.add_argument("--variants", nargs="+", help="CSV(s) with gene and variant_key columns")
    ap.add_argument("--cols", default=None, help="comma-separated column names/patterns to keep")
    ap.add_argument("--all-cols", action="store_true", help="keep every non-ClinVar column")
    ap.add_argument("--region", default=None, help="chrom:start-end (1-based, GRCh38). Keeps every row in the region instead of looking up a variant list")
    ap.add_argument("--gene", default=None, help="with --region: keep only rows whose genename contains this symbol")
    ap.add_argument("--out", default="data/dbnsfp_raw.tsv")
    a = ap.parse_args()

    src = Source(a.url)
    names = read_header(src)
    if a.list_columns:
        for i, n in enumerate(names):
            if a.grep.lower() in n.lower():
                print(f"{i:4d}  {n}")
        print(f"\n{len(names)} columns. Downloaded {src.n_bytes / 1e3:.0f} KB.")
        return
    if not a.variants and not a.region:
        sys.exit("--variants is required unless --list-columns is used")

    # essential columns
    ix = {}
    for k, pats in ESSENTIAL.items():
        ix[k] = find_col(names, pats)
        if ix[k] is None:
            sys.exit(f"Could not find the '{k}' column; run --list-columns and tell me the names.")
    # columns to keep
    patterns = [p.strip() for p in a.cols.split(",")] if a.cols else DEFAULT_COLS
    keep, unmatched = [], []
    if a.all_cols:
        keep = list(range(len(names)))
    else:
        for p in patterns:
            hits = [i for i, n in enumerate(names) if fnmatch.fnmatch(n.lstrip("#").lower(), p.lower())]
            (keep.extend(hits) if hits else unmatched.append(p))
    keep = [i for i in dict.fromkeys(keep) if "clinvar" not in names[i].lower()]   # no label leakage
    out_names = [names[i].lstrip("#") for i in keep]

    if a.region:
        run_region(a, src, ix, keep, out_names, names)
        return

    # variants -> per-gene regions + wanted keys
    frames = []
    for f in a.variants:
        try:
            d = pd.read_csv(f, usecols=["gene", "variant_key"])
        except FileNotFoundError:
            sys.exit(f"ERROR: {f} does not exist. Run curate_clinvar.py first.")
        except pd.errors.EmptyDataError:
            sys.exit(f"ERROR: {f} is empty (0 bytes). Re-run curate_clinvar.py to regenerate it.")
        except ValueError as e:
            sys.exit(f"ERROR: {f} lacks 'gene'/'variant_key' columns ({e}).")
        if d.empty:
            print(f"WARNING: {f} has a header but no rows; skipping.")
            continue
        frames.append(d)
    if not frames:
        sys.exit("ERROR: no variants to look up.")
    
    v = pd.concat(frames).drop_duplicates()
    parts = v["variant_key"].str.split(":", expand=True)
    v["chrom"], v["pos"], v["ref"], v["alt"] = parts[0], parts[1].astype(int), parts[2], parts[3]
    wanted = set(zip(v["chrom"], v["pos"], v["ref"], v["alt"]))
    found, n_scanned = set(), 0
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["variant_key"] + out_names)
        for gene, g in v.groupby("gene"):
            for chrom, gc in g.groupby("chrom"):
                lo, hi = int(gc["pos"].min()), int(gc["pos"].max())
                b0 = src.n_bytes
                lines = fetch_lines(src, tbx_cache(a.tbi), chrom, lo, hi)
                kept = 0
                for line in lines:
                    f = line.split("\t")
                    key = (f[ix["chr"]].replace("chr", ""), int(f[ix["pos"]]), f[ix["ref"]], f[ix["alt"]])
                    if key in wanted:
                        w.writerow([":".join(map(str, key))] + [f[i] for i in keep])
                        found.add(key); kept += 1
                n_scanned += len(lines)
                print(f"{gene:6s} chr{chrom}:{lo}-{hi}  {len(lines):6d} rows scanned, {kept:5d} kept, "
                      f"{(src.n_bytes - b0) / 1e6:6.1f} MB downloaded")
    print(f"\nMatched {len(found)} of {len(wanted)} variant keys ({100 * len(found) / max(1, len(wanted)):.1f}%). "
          f"Total download {src.n_bytes / 1e6:.1f} MB in {src.n_requests} requests.")
    print(f"Wrote {a.out} with {len(out_names)} columns: {', '.join(out_names)}")
    if unmatched:
        print("Patterns that matched NO column (check names with --list-columns):", ", ".join(unmatched))
    if len(found) < 0.8 * len(wanted):
        print("WARNING: fewer than 80% of variants matched. Possible causes: chromosome naming, "
              "different coordinates, or variants that are not nsSNVs in dbNSFP.")


def run_region(a, src, ix, keep, out_names, names):
    """Write every row in chrom:start-end (optionally only those listing --gene in genename)"""
    try:
        chrom, rng = a.region.replace(",", "").split(":")
        lo, hi = (int(x) for x in rng.split("-"))
    except ValueError:
        sys.exit("ERROR: --region must look like 22:28687000-28745000")
    gi = find_col(names, ["genename"])
    if a.gene and gi is None:
        sys.exit("ERROR: --gene needs a 'genename' column in dbNSFP")
    lines = fetch_lines(src, tbx_cache(a.tbi), chrom, lo, hi)
    n = 0
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["variant_key"] + out_names)
        for line in lines:
            f = line.split("\t")
            p = int(f[ix["pos"]])
            if p < lo or p > hi:    # tabix returns whole blocks; trim to the region
                continue
            if a.gene and a.gene.lower() not in [g.lower() for g in f[gi].split(";")]:
                continue
            key = (f[ix["chr"]].replace("chr", ""), p, f[ix["ref"]], f[ix["alt"]])
            w.writerow([":".join(map(str, key))] + [f[i] for i in keep])
            n += 1
    print(f"Region {a.region}: {len(lines)} rows scanned, {n} written to {a.out} "
          f"({src.n_bytes / 1e6:.1f} MB downloaded in {src.n_requests} requests).")
    if n == 0:
        print("WARNING: no rows written. Check the region, chromosome naming, and --gene spelling.")

_TBX = {}


def tbx_cache(path):
    if path not in _TBX:
        _TBX[path] = Tabix(path)
    return _TBX[path]


if __name__ == "__main__":
    try:
        main()
    except (RangeNotSupported, RuntimeError, KeyError) as e:
        sys.exit(f"ERROR: {e}")
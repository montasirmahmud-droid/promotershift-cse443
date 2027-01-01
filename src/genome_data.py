"""Download EPDnew promoters + genomes and build a labelled dataset per species:
positives = EPDnew promoter windows, negatives = GC-matched non-promoter genomic windows."""
import gzip
import shutil
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import data_path, gc_content

COMP = str.maketrans("ACGT", "TGCA")


def revcomp(s):
    return s.translate(COMP)[::-1]


def download(url, dest, gunzip=False, retries=50):
    import time
    import urllib.error
    dest = Path(dest)
    if dest.exists():
        print(f"  [skip] {dest.name} exists")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url}")
    for attempt in range(retries):
        done = tmp.stat().st_size if tmp.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                length = int(r.headers.get("Content-Length", 0))
                if r.status == 206:
                    total, mode = done + length, "ab"
                else:
                    total, mode = length, "wb"
                with open(tmp, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
            if total and tmp.stat().st_size < total:
                raise IOError("incomplete")
            break
        except urllib.error.HTTPError as e:
            if e.code == 416:      # already fully downloaded
                break
            print(f"  HTTP error {e.code}; retry {attempt + 1}/{retries}")
            time.sleep(5)
        except Exception as e:
            print(f"  interrupted ({e}); resuming, retry {attempt + 1}/{retries}")
            time.sleep(5)
    else:
        raise RuntimeError(f"download failed: {url}")
    if gunzip or url.endswith(".gz"):
        with gzip.open(tmp, "rb") as fi, open(dest, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        tmp.unlink()
    else:
        tmp.rename(dest)


def download_species(cfg, sp):
    src = cfg["sources"][sp]
    download(src["bed"], data_path(cfg, "raw", f"{sp}.bed"))
    download(src["genome"], data_path(cfg, "raw", f"{sp}.fa"), gunzip=True)


def _resolver(names):
    names = set(names)

    def resolve(c):
        for cand in (c, c.replace("chr", "", 1), "chr" + c, "MT" if c in ("chrM", "M") else c):
            if cand in names:
                return cand
        return None
    return resolve


def read_bed(path):
    rows = []
    for line in open(path):
        if line.startswith(("track", "browser", "#")) or not line.strip():
            continue
        f = line.split()                      # EPDnew files are space-separated
        start, end, strand = int(f[1]), int(f[2]), f[5]
        if len(f) >= 8:                       # thickStart / thickEnd mark the TSS
            tss = int(f[6]) if strand == "+" else int(f[7]) - 1
        else:                                 # fallback: window is -49..+10 around the TSS
            tss = start + 49 if strand == "+" else end - 50
        rows.append((f[0], start, end, f[3], strand, tss))
    return pd.DataFrame(rows, columns=["chrom", "start", "end", "name", "strand", "tss"])


def build_species(cfg, sp, rng):
    from pyfaidx import Fasta
    up, down = cfg["window"]["upstream"], cfg["window"]["downstream"]
    L = up + down + 1
    genome = Fasta(str(data_path(cfg, "raw", f"{sp}.fa")), as_raw=True, sequence_always_upper=True)
    resolve = _resolver(genome.keys())
    bed = read_bed(data_path(cfg, "raw", f"{sp}.bed"))
    bed["chrom"] = bed["chrom"].map(resolve)
    bed = bed.dropna(subset=["chrom"]).reset_index(drop=True)
    print(f"  {len(bed)} EPDnew entries on known chromosomes")

    # all TSS positions per chromosome (used to keep negatives away from promoters)
    tss_by_chr = {c: np.sort(g.tss.values) for c, g in bed.groupby("chrom")}

    # --- positives (drop near-duplicate TSSs < 100 bp apart on the same strand) ---
    pos = []
    last = defaultdict(lambda: -10**9)
    for r in bed.sort_values(["chrom", "strand", "tss"]).itertuples():
        key = (r.chrom, r.strand)
        if r.tss - last[key] < 100:
            continue
        s, e = (r.tss - up, r.tss + down + 1) if r.strand == "+" else (r.tss - down, r.tss + up + 1)
        if s < 0 or e > len(genome[r.chrom]):
            continue
        seq = genome[r.chrom][s:e]
        if len(seq) != L or set(seq) - set("ACGT"):
            continue
        last[key] = r.tss
        pos.append((r.chrom, r.tss, r.strand, seq if r.strand == "+" else revcomp(seq)))
    pos = pd.DataFrame(pos, columns=["chrom", "pos", "strand", "seq"])
    if len(pos) > cfg["max_pos_per_species"]:
        pos = pos.sample(cfg["max_pos_per_species"], random_state=int(rng.integers(1e9))).reset_index(drop=True)
    pos["label"] = 1
    print(f"  {len(pos)} positive promoters")

    # --- negatives: random windows far from every TSS, then GC-matched ---
    chroms = sorted(pos.chrom.unique())
    lens = np.array([len(genome[c]) for c in chroms], float)
    n_pool = len(pos) * cfg["neg_pool_factor"]
    which = rng.choice(len(chroms), size=n_pool, p=lens / lens.sum())
    pool = []
    for ci, c in enumerate(chroms):
        n_c = int((which == ci).sum())
        starts = rng.integers(0, int(lens[ci]) - L, size=n_c)
        tss = tss_by_chr.get(c, np.array([], int))
        for s in starts:
            if len(tss):
                i = np.searchsorted(tss, s - cfg["neg_min_dist"])
                if i < len(tss) and tss[i] <= s + L + cfg["neg_min_dist"]:
                    continue
            seq = genome[c][s:s + L]
            if len(seq) == L and not (set(seq) - set("ACGT")):
                pool.append((c, int(s), "+", seq))
    pool = pd.DataFrame(pool, columns=["chrom", "pos", "strand", "seq"])
    pool["gc"] = pool.seq.map(gc_content)
    pos["gc"] = pos.seq.map(gc_content)

    nb = cfg["neg_gc_bins"]
    edges = np.linspace(0, 1, nb + 1)
    pb = np.clip(np.digitize(pos.gc, edges) - 1, 0, nb - 1)
    qb = np.clip(np.digitize(pool.gc, edges) - 1, 0, nb - 1)
    keep_pos, keep_neg = [], []
    for b in range(nb):
        pidx = np.where(pb == b)[0]
        avail = np.where(qb == b)[0]
        take = min(len(pidx), len(avail))
        if take < len(pidx):
            print(f"  GC bin {edges[b]:.2f}-{edges[b+1]:.2f}: only {take}/{len(pidx)} negatives found -> "
                  f"dropping {len(pidx) - take} positives to keep GC balance")
        if take == 0:
            continue
        keep_pos.extend(rng.choice(pidx, size=take, replace=False))
        keep_neg.extend(rng.choice(avail, size=take, replace=False))
    pos = pos.iloc[keep_pos].copy()
    neg = pool.iloc[keep_neg].copy()
    neg["label"] = 0
    print(f"  {len(pos)} positives / {len(neg)} negatives after exact GC balancing "
          f"(mean GC pos={pos.gc.mean():.3f} neg={neg.gc.mean():.3f})")

    df = pd.concat([pos, neg], ignore_index=True)
    df["species"] = sp
    df["id"] = [f"{sp}_{i}" for i in range(len(df))]
    return df[["id", "species", "chrom", "pos", "strand", "seq", "label", "gc"]]
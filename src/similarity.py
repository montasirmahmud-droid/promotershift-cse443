"""Sequence similarity: clustering (MMseqs2 or a pure-python k-mer fallback) and
cross-species similarity filtering. Used to build homology-aware splits."""
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

_LUT = np.full(256, 255, dtype=np.uint8)
for _i, _c in enumerate(b"ACGT"):
    _LUT[_c] = _i


def canonical_kmers(seq, k):
    """Unique canonical (strand-independent) k-mer codes of a sequence."""
    a = _LUT[np.frombuffer(seq.encode(), dtype=np.uint8)].astype(np.int64)
    n = len(a) - k + 1
    fwd = np.zeros(n, np.int64)
    rc = np.zeros(n, np.int64)
    comp = 3 - a
    for j in range(k):
        fwd = fwd * 4 + a[j:j + n]
        rc += comp[j:j + n] << (2 * j)
    return np.unique(np.minimum(fwd, rc))


def kmer_matrix(seqs, k):
    rows = [canonical_kmers(s, k) for s in seqs]
    indptr = np.cumsum([0] + [len(r) for r in rows])
    indices = np.concatenate(rows)
    data = np.ones(len(indices), np.float32)
    return sp.csr_matrix((data, indices, indptr), shape=(len(seqs), 4 ** k))


def _frac_chunk(A, BT, nA, nB, s, e):
    S = (A[s:e] @ BT).tocoo()
    frac = S.data / np.minimum(nA[s + S.row], nB[S.col])
    return s + S.row, S.col, frac


def cluster_kmer(seqs, k=10, thr=0.10, chunk=500):
    """Single-linkage clusters: two sequences are linked if they share >= thr of their
    canonical k-mers (relative to the shorter one). Pure numpy/scipy, no external tool."""
    A = kmer_matrix(seqs, k)
    n = A.shape[0]
    nA = np.asarray(A.sum(1)).ravel()
    AT = A.T.tocsr()
    rr, cc = [], []
    for s in range(0, n, chunk):
        r, c, f = _frac_chunk(A, AT, nA, nA, s, min(n, s + chunk))
        m = (f >= thr) & (r < c)
        rr.append(r[m]); cc.append(c[m])
    rr, cc = np.concatenate(rr), np.concatenate(cc)
    g = sp.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    return labels


def cluster_mmseqs(seqs, identity=0.8, threads=4):
    """MMseqs2 easy-cluster (nucleotide). Returns cluster label per sequence."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fa = td / "in.fa"
        with open(fa, "w") as f:
            for i, s in enumerate(seqs):
                f.write(f">s{i}\n{s}\n")
        cmd = ["mmseqs", "easy-cluster", str(fa), str(td / "out"), str(td / "tmp"),
               "--min-seq-id", str(identity), "-c", "0.8", "--cov-mode", "1",
               "--threads", str(threads)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        labels = np.full(len(seqs), -1)
        for line in open(td / "out_cluster.tsv"):
            rep, mem = line.split()
            labels[int(mem[1:])] = int(rep[1:])
        assert (labels >= 0).all()
        return np.unique(labels, return_inverse=True)[1]


def cluster_sequences(seqs, ccfg):
    method = ccfg["method"]
    if method == "auto":
        method = "mmseqs" if shutil.which("mmseqs") else "kmer"
    if method == "mmseqs":
        try:
            print("  clustering with MMseqs2")
            return cluster_mmseqs(seqs, ccfg["identity"])
        except Exception as e:
            print(f"  MMseqs2 failed ({e}); falling back to k-mer clustering")
    print("  clustering with k-mer fallback")
    return cluster_kmer(seqs, ccfg["kmer_k"], ccfg["min_shared_frac"])


def max_similarity(query_seqs, ref_seqs, k=10, chunk=500):
    """For every query sequence, max shared-canonical-k-mer fraction to any reference seq."""
    Q, R = kmer_matrix(query_seqs, k), kmer_matrix(ref_seqs, k)
    nQ, nR = np.asarray(Q.sum(1)).ravel(), np.asarray(R.sum(1)).ravel()
    RT = R.T.tocsr()
    out = np.zeros(Q.shape[0], np.float32)
    for s in range(0, Q.shape[0], chunk):
        r, c, f = _frac_chunk(Q, RT, nQ, nR, s, min(Q.shape[0], s + chunk))
        np.maximum.at(out, r, f)
    return out

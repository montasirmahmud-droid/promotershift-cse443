import numpy as np


def kmer_counts(idx, k, chunk=4000):
    """idx: (N, L) int array of 0..3 -> (N, 4^k) float32 k-mer frequencies."""
    N, L = idx.shape
    n = L - k + 1
    out = np.zeros((N, 4 ** k), np.float32)
    for s in range(0, N, chunk):
        x = idx[s:s + chunk]
        codes = np.zeros((len(x), n), np.int64)
        for j in range(k):
            codes = codes * 4 + x[:, j:j + n]
        off = np.arange(len(x))[:, None] * 4 ** k
        c = np.bincount((codes + off).ravel(), minlength=len(x) * 4 ** k)
        out[s:s + len(x)] = c.reshape(len(x), 4 ** k) / n
    return out


def gc_features(idx):
    gc = ((idx == 1) | (idx == 2)).mean(1, keepdims=True).astype(np.float32)
    return np.hstack([gc, gc ** 2])

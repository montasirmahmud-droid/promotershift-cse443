"""Step 1: download -> build dataset -> homology clustering -> splits -> cross-species filters.

    python -m src.prepare_data --config configs/default.yaml
"""
import argparse
import json

import numpy as np
import pandas as pd

from . import genome_data
from .similarity import cluster_sequences, max_similarity
from .utils import data_path, load_config


def cluster_split(clusters, fracs, seed):
    """Assign whole clusters to train/val/test so no cluster spans two splits.
    Largest clusters are placed first, each into the split with the biggest remaining deficit,
    so a few giant clusters can never leave val/test empty."""
    rng = np.random.default_rng(seed)
    ids, counts = np.unique(clusters, return_counts=True)
    n = counts.sum()
    target = {k: fracs[k] * n for k in ("train", "val", "test")}
    filled = {k: 0 for k in target}
    order = np.lexsort((rng.random(len(ids)), -counts))   # size descending, random tie-break
    assign = {}
    for i in order:
        k = max(target, key=lambda j: target[j] - filled[j])
        assign[ids[i]] = k
        filled[k] += counts[i]
    return np.array([assign[c] for c in clusters])


def random_split(labels, fracs, seed):
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(labels))
    tr, rest = train_test_split(idx, train_size=fracs["train"], stratify=labels, random_state=seed)
    rel = fracs["val"] / (fracs["val"] + fracs["test"])
    va, te = train_test_split(rest, train_size=rel, stratify=labels[rest], random_state=seed)
    out = np.empty(len(labels), dtype=object)
    out[tr], out[va], out[te] = "train", "val", "test"
    return out


def finish_species(cfg, df):
    """Add cluster + split columns to a species dataframe (shared by real and synthetic data)."""
    print("  clustering...")
    df["cluster"] = cluster_sequences(df.seq.tolist(), cfg["clustering"])
    df["split_hom"] = cluster_split(df.cluster.values, cfg["split_fractions"], cfg["split_seed"])
    df["split_rand"] = random_split(df.label.values, cfg["split_fractions"], cfg["split_seed"])
    return df


def cross_filters(cfg, dfs):
    """keep-mask for each ordered pair (A->B): B rows NOT similar to A's training sequences."""
    k, thr = cfg["clustering"]["kmer_k"], cfg["clustering"]["min_shared_frac"]
    for a, da in dfs.items():
        ref = da[da.split_hom == "train"].seq.tolist()
        for b, db in dfs.items():
            if a == b:
                continue
            f = data_path(cfg, "processed", f"xfilter_{a}__{b}.npy")
            if f.exists():
                continue
            sim = max_similarity(db.seq.tolist(), ref, k)
            keep = sim < thr
            np.save(f, keep)
            print(f"  filter {a}->{b}: keeping {keep.mean():.1%} of {b} (rest similar to {a} train)")


def stats_table(dfs):
    rows = []
    for sp, d in dfs.items():
        big = d.cluster.value_counts().iloc[0]
        r = dict(species=sp, n=len(d), n_pos=int(d.label.sum()), n_neg=int((1 - d.label).sum()),
                 gc_pos=round(d[d.label == 1].gc.mean(), 3), gc_neg=round(d[d.label == 0].gc.mean(), 3),
                 n_clusters=d.cluster.nunique(), largest_cluster=int(big))
        for s in ("train", "val", "test"):
            m = d.split_hom == s
            r[f"hom_{s}_n"] = int(m.sum()); r[f"hom_{s}_pos"] = round(d[m].label.mean(), 3)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--force", action="store_true", help="rebuild even if processed files exist")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rng = np.random.default_rng(cfg["split_seed"])
    dfs = {}
    for sp in cfg["species"]:
        out = data_path(cfg, "processed", f"{sp}.csv")
        if out.exists() and not args.force:
            print(f"[{sp}] processed file exists, loading")
            dfs[sp] = pd.read_csv(out)
            continue
        print(f"[{sp}]")
        if not args.skip_download:
            genome_data.download_species(cfg, sp)
        df = genome_data.build_species(cfg, sp, rng)
        df = finish_species(cfg, df)
        df.to_csv(out, index=False)
        dfs[sp] = df
    if cfg["cross_species_filter"]:
        cross_filters(cfg, dfs)
    st = stats_table(dfs)
    st.to_csv(data_path(cfg, "processed", "data_stats.csv"), index=False)
    print(st.to_string(index=False))


if __name__ == "__main__":
    main()

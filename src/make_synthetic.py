"""Synthetic stand-in for EPDnew, ONLY for smoke-testing the pipeline offline.
Each 'species' has its own promoter motif set so cross-species transfer is non-trivial.
Results on this data mean nothing biologically."""
import argparse

import numpy as np
import pandas as pd

from .prepare_data import finish_species, cross_filters, stats_table
from .utils import data_path, gc_content, load_config

MOTIFS = {"human": ["TATAAA", "GGGCGG"], "mouse": ["TATAAA", "CCAAT"],
          "fly": ["TATAAA", "TCAGT"], "arabidopsis": ["TATATA", "TTGACA"]}


def make(cfg, sp, n, rng, L=300):
    gc_target = {"human": .55, "mouse": .52, "fly": .45, "arabidopsis": .38}[sp]
    rows = []
    for label in (1, 0):
        for _ in range(n):
            gc = np.clip(rng.normal(gc_target, .06), .25, .75)
            p = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]
            s = list("".join(rng.choice(list("ACGT"), size=L, p=p)))
            if label:
                for m, pos in zip(MOTIFS[sp], (219, 180)):
                    if rng.random() < .8:
                        s[pos:pos + len(m)] = m
            seq = "".join(s)
            rows.append((label, seq, gc_content(seq)))
    df = pd.DataFrame(rows, columns=["label", "seq", "gc"])
    df["species"], df["chrom"], df["pos"], df["strand"] = sp, "chr1", 0, "+"
    df["id"] = [f"{sp}_{i}" for i in range(len(df))]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/smoke.yaml")
    ap.add_argument("--n", type=int, default=600, help="positives per species")
    a = ap.parse_args()
    cfg = load_config(a.config)
    rng = np.random.default_rng(0)
    dfs = {}
    for sp in cfg["species"]:
        print(f"[{sp}] synthetic")
        df = finish_species(cfg, make(cfg, sp, a.n, rng))
        df.to_csv(data_path(cfg, "processed", f"{sp}.csv"), index=False)
        dfs[sp] = df
    cross_filters(cfg, dfs)
    stats_table(dfs).to_csv(data_path(cfg, "processed", "data_stats.csv"), index=False)


if __name__ == "__main__":
    main()

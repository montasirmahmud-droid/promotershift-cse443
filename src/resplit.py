import argparse

import pandas as pd

from .prepare_data import cluster_split, random_split
from .utils import data_path, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    for sp in cfg["species"]:
        f = data_path(cfg, "processed", f"{sp}.csv")
        d = pd.read_csv(f)
        d["split_hom"] = cluster_split(d.cluster.values, cfg["split_fractions"], cfg["split_seed"])
        d["split_rand"] = random_split(d.label.values, cfg["split_fractions"], cfg["split_seed"])
        d.to_csv(f, index=False)
        print(sp, {s: (int((d.split_hom == s).sum()), round(d[d.split_hom == s].label.mean(), 3))
                   for s in ("train", "val", "test")})
    for f in data_path(cfg, "processed", "x").parent.glob("xfilter_*.npy"):
        f.unlink()


if __name__ == "__main__":
    main()

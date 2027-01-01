"""Optional step: pre-compute and cache frozen LM embeddings for all species.

    python -m src.embeddings --config configs/default.yaml
(experiments.py also does this lazily, but running it first makes failures obvious early.)"""
import argparse

import pandas as pd

from .lm import get_embeddings
from .utils import data_path, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    for sp in cfg["species"]:
        df = pd.read_csv(data_path(cfg, "processed", f"{sp}.csv"))
        for lm in cfg["lm"]:
            e = get_embeddings(cfg, lm, sp, df.seq.tolist())
            print(f"{sp:12s} {lm:8s} {e.shape}")


if __name__ == "__main__":
    main()

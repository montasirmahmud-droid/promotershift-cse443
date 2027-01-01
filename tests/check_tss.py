import numpy as np, pandas as pd
from src.utils import load_config, data_path, seq_to_idx
cfg = load_config("configs/fast.yaml")
for sp in cfg["species"]:
    d = pd.read_csv(data_path(cfg, "processed", f"{sp}.csv"))
    x = seq_to_idx(d[d.label == 1].seq.tolist())
    print(sp)
    for i in (247, 248, 249, 250):
        f = np.bincount(x[:, i], minlength=4) / len(x)
        print("  index", i, dict(zip("ACGT", f.round(2))))

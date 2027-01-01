import pandas as pd
for s in ["human", "mouse", "fly", "arabidopsis"]:
    d = pd.read_csv(f"data/processed/{s}.csv")
    tr = set(d[d.split_rand == "train"].cluster)
    te = d[d.split_rand == "test"]
    print(f"{s:12s} {100 * te.cluster.isin(tr).mean():.1f}% of random-split test sequences share a cluster with training")

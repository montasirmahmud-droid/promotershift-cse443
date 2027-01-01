import argparse

import numpy as np
import pandas as pd

from .metrics import compute_metrics
from .utils import data_path, load_config, results_path

ORDER = ["gc_logreg", "kmer_logreg", "cnn", "cnn_bilstm", "fusion", "dnabert2_frozen", "nt_frozen",
         "fusion_concat", "fusion_onehot_only", "fusion_emb_only", "dnabert2_ft", "nt_ft"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    sps = cfg["species"]
    df = {sp: pd.read_csv(data_path(cfg, "processed", f"{sp}.csv")) for sp in sps}
    rows = []
    for f in sorted(results_path(cfg, "preds").glob("*_homology_*_s*.npz")):
        train, rest = f.stem.split("_homology_")
        model, seed = rest.rsplit("_s", 1)
        P = np.load(f)
        for te in sps:
            if f"p_{te}" not in P:
                continue
            m = (df[te].split_hom == "test").values
            if te != train:
                xf = data_path(cfg, "processed", f"xfilter_{train}__{te}.npy")
                if xf.exists():
                    m = m & np.load(xf)
            r = compute_metrics(df[te].label.values[m], P[f"p_{te}"][m])
            rows.append(dict(train=train, test=te, model=model, seed=int(seed), n=int(m.sum()),
                             mcc=r["mcc"], auprc=r["auprc"]))
    R = pd.DataFrame(rows)
    R.to_csv(results_path(cfg, "tables", "like_for_like_raw.csv"), index=False)
    out = []
    for model in [m for m in ORDER if m in set(R.model)]:
        g = R[R.model == model]
        M = g.groupby(["train", "test"]).mcc.mean().unstack().reindex(index=sps, columns=sps)
        M.round(3).to_csv(results_path(cfg, "tables", f"like_for_like_mcc_{model}.csv"))
        eye = np.eye(len(sps), dtype=bool)
        out.append(dict(model=model, within=np.nanmean(M.values[eye]), cross=np.nanmean(M.values[~eye])))
        print(f"\n{model} (MCC on target test split; rows=train, cols=test)\n{M.round(2).to_string()}")
    S = pd.DataFrame(out)
    S["gap"] = S.within - S.cross
    S.round(3).to_csv(results_path(cfg, "tables", "table3b_transfer_gap_like_for_like.csv"), index=False)
    print("\n", S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

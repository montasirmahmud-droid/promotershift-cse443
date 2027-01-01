"""Turn results/ into ready-to-\\input LaTeX tables (results/report_tables/*.tex).

    python -m src.report_tables --config configs/fast.yaml
Run after experiments, analyze and like_for_like. Std = population std over seeds."""
import argparse

import numpy as np
import pandas as pd

from .metrics import METRICS
from .utils import data_path, load_config, results_path

NAMES = {"gc_logreg": "GC logistic reg.", "kmer_logreg": "5-mer logistic reg.", "cnn": "CNN",
         "cnn_bilstm": "CNN-BiLSTM", "fusion": "Fusion (gated)", "fusion_concat": "Fusion (concat)",
         "fusion_onehot_only": "Fusion, one-hot only", "fusion_emb_only": "Fusion, embedding only",
         "dnabert2_frozen": "DNABERT-2 (frozen)", "nt_frozen": "NT v2-50M (frozen)",
         "dnabert2_ft": "DNABERT-2 (fine-tuned)", "nt_ft": "NT v2-50M (fine-tuned)"}
ORDER = list(NAMES)
SPNAME = {"human": "Human", "mouse": "Mouse", "fly": "Fly", "arabidopsis": "Arabidopsis"}


def pm(m, s, bold=False):
    t = f"{m:.3f} $\\pm$ {s:.3f}"
    return f"\\textbf{{{t}}}" if bold else t


def write(cfg, name, df, caption, label, colfmt=None):
    cols = colfmt or "l" + "c" * (df.shape[1] - 1)
    body = df.to_latex(index=False, escape=False, column_format=cols, header=True)
    body = ("\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n" + body + "}\n")
    tex = ("\\begin{table}[t]\n\\centering\\small\n" + body +
           f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n")
    results_path(cfg, "report_tables", f"{name}.tex").write_text(tex, encoding="utf-8")
    print("wrote", name)


def models_in(r):
    return [m for m in ORDER if m in set(r.model)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    r = pd.read_csv(results_path(cfg, "raw_results.csv"))
    sps = [s for s in cfg["species"] if s in set(r.train_species)]
    h = r[(r.split == "homology") & (r.eval_set == "test")]

    # 1. dataset table
    st = pd.read_csv(data_path(cfg, "processed", "data_stats.csv")).set_index("species").loc[sps]
    d = pd.DataFrame({"Species": [SPNAME[s] for s in sps], "Positives": st.n_pos.values, "Negatives": st.n_neg.values,
                      "GC pos.": st.gc_pos.map("{:.3f}".format).values, "GC neg.": st.gc_neg.map("{:.3f}".format).values,
                      "Clusters": st.n_clusters.values, "Largest": st.largest_cluster.values,
                      "Train/Val/Test": [f"{a}/{b}/{c}" for a, b, c in zip(st.hom_train_n, st.hom_val_n, st.hom_test_n)]})
    write(cfg, "tab_dataset", d, "Datasets after GC balancing and homology-aware splitting (80/10/10 by cluster).", "tab:dataset")

    # 2. within-species tables (MCC, AUPRC): mean +- std over seeds
    for metric in ("mcc", "auprc"):
        rows = []
        g = h.groupby(["model", "train_species"])[metric].agg(["mean", "std"]).fillna(0)
        g["std"] = h.groupby(["model", "train_species"])[metric].std(ddof=0).fillna(0)
        best = {s: g.xs(s, level="train_species")["mean"].drop(["gc_logreg", "kmer_logreg"], errors="ignore").max() for s in sps}
        for m in models_in(h):
            row = {"Model": NAMES[m]}
            for s in sps:
                mu, sd = g.loc[(m, s)]["mean"], g.loc[(m, s)]["std"]
                row[SPNAME[s]] = pm(mu, sd, bold=abs(mu - best[s]) < 1e-12)
            rows.append(row)
        write(cfg, f"tab_within_{metric}", pd.DataFrame(rows),
              f"Within-species {metric.upper()} on the homology-aware test split (mean $\\pm$ std over seeds). Best non-baseline model per species in bold.",
              f"tab:within_{metric}")

    # 3. appendix: all metrics per species
    for s in sps:
        rows = []
        for m in models_in(h):
            q = h[(h.model == m) & (h.train_species == s)]
            rows.append({"Model": NAMES[m], **{k.upper() if k in ("mcc", "auroc", "auprc") else k.capitalize():
                         pm(q[k].mean(), q[k].std(ddof=0)) for k in METRICS}})
        write(cfg, f"tab_allmetrics_{s}", pd.DataFrame(rows),
              f"All metrics, {SPNAME[s]}, homology-aware test split (mean $\\pm$ std over seeds).", f"tab:all_{s}")

    # 4. random vs homology split
    t = r[r.eval_set == "test"]
    rows = []
    for m in models_in(t):
        a = t[(t.model == m) & (t.split == "random")].groupby("train_species").mcc.mean()
        b = t[(t.model == m) & (t.split == "homology")].groupby("train_species").mcc.mean()
        if len(a) == 0:
            continue
        rows.append({"Model": NAMES[m], "Random": f"{a.mean():.3f}", "Homology-aware": f"{b.loc[a.index].mean():.3f}",
                     "Drop": f"{(a - b.loc[a.index]).mean():.3f}"})
    write(cfg, "tab_split", pd.DataFrame(rows),
          "MCC under random vs homology-aware splits (mean over the four species and seeds).", "tab:split")

    # 5. transfer (like-for-like), std over seeds of the species-averaged value
    f = results_path(cfg, "tables", "like_for_like_raw.csv")
    if f.exists():
        L = pd.read_csv(f)
        L["within"] = L.train == L.test
        rows, abl = [], []
        for m in models_in(L):
            q = L[L.model == m]
            w = q[q.within].groupby("seed").mcc.mean()
            x = q[~q.within].groupby("seed").mcc.mean()
            row = {"Model": NAMES[m], "Within": pm(w.mean(), w.std(ddof=0)), "Cross-species": pm(x.mean(), x.std(ddof=0)),
                   "Gap": f"{w.mean() - x.mean():.3f}"}
            rows.append(row)
            if m in ("cnn", "fusion", "fusion_concat", "fusion_onehot_only", "fusion_emb_only"):
                abl.append(row)
        write(cfg, "tab_transfer", pd.DataFrame(rows),
              "MCC within species vs on unseen species (target test split, similarity-filtered); std over seeds of the species-averaged MCC.", "tab:transfer")
        write(cfg, "tab_ablation", pd.DataFrame(abl),
              "Fusion ablation: gated vs concatenation vs single-stream variants, with the CNN for reference.", "tab:ablation")
    else:
        print("like_for_like_raw.csv missing: run  python -m src.like_for_like  first")


if __name__ == "__main__":
    main()

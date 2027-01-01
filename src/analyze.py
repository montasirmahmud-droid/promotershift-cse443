"""Step 3: aggregate results -> tables (CSV + LaTeX) and figures.

    python -m src.analyze --config configs/default.yaml
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import METRICS
from .utils import data_path, load_config, results_path

MODEL_ORDER = ["gc_logreg", "kmer_logreg", "cnn", "cnn_bilstm", "fusion", "dnabert2_frozen",
               "nt_frozen", "dnabert2_ft", "nt_ft", "fusion_concat", "fusion_onehot_only", "fusion_emb_only"]


def ms(x, d=3):
    x = x.dropna()
    if len(x) == 0:
        return "-"
    s = x.std(ddof=0) if len(x) > 1 else 0.0
    return f"{x.mean():.{d}f}Â±{s:.{d}f}"


def order(models):
    return [m for m in MODEL_ORDER if m in set(models)]


def save(df, cfg, name, index=True):
    df.to_csv(results_path(cfg, "tables", f"{name}.csv"), index=index)
    with open(results_path(cfg, "tables", f"{name}.tex"), "w") as f:
        f.write(df.to_latex(index=index, escape=True))


def full_table(r, cfg):
    """Every model x species x all 7 metrics (meanÂ±std over seeds), homology-aware split, own test set."""
    w = r[(r.split == "homology") & (r.eval_set == "test")]
    rows = []
    for (sp, m), g in w.groupby(["train_species", "model"]):
        rows.append(dict(species=sp, model=m, seeds=g.seed.nunique(), **{k: ms(g[k]) for k in METRICS}))
    t = pd.DataFrame(rows)
    t["o"] = t.model.map({m: i for i, m in enumerate(MODEL_ORDER)})
    t = t.sort_values(["species", "o"]).drop(columns="o")
    save(t, cfg, "table1_within_species_homology_split_all_metrics", index=False)
    for metric in ("mcc", "auprc"):
        p = w.groupby(["model", "train_species"])[metric].apply(ms).unstack()
        save(p.loc[order(p.index)], cfg, f"table1_{metric}_pivot")


def split_inflation(r, cfg):
    w = r[(r.eval_set == "test")]
    g = w.groupby(["train_species", "model", "split"])[["mcc", "auprc"]].mean().unstack("split")
    if ("mcc", "random") not in g.columns:
        return
    out = pd.DataFrame({"MCC_random": g[("mcc", "random")], "MCC_homology": g[("mcc", "homology")],
                        "AUPRC_random": g[("auprc", "random")], "AUPRC_homology": g[("auprc", "homology")]}).dropna()
    out["MCC_drop"] = out.MCC_random - out.MCC_homology
    out["AUPRC_drop"] = out.AUPRC_random - out.AUPRC_homology
    out = out.round(3).reset_index()
    save(out, cfg, "table2_random_vs_homology_split", index=False)
    s = out.groupby("model")[["MCC_random", "MCC_homology", "MCC_drop"]].mean().round(3)
    save(s.loc[order(s.index)], cfg, "table2b_split_inflation_mean_over_species")


def cross_species(r, cfg, species):
    h = r[r.split == "homology"]
    figs = {}
    for variant, ev in (("raw", "all"), ("filtered", "all_filtered")):
        models = order(h.model.unique())
        mats = {}
        for m in models:
            M = pd.DataFrame(np.nan, index=species, columns=species)
            for a in species:
                for b in species:
                    g = h[(h.model == m) & (h.train_species == a) & (h.test_species == b) &
                          (h.eval_set == ("test" if a == b else ev))]
                    if len(g):
                        M.loc[a, b] = g.mcc.mean()
            mats[m] = M
            M.round(3).to_csv(results_path(cfg, "tables", f"cross_species_mcc_{variant}_{m}.csv"))
        figs[variant] = mats
        nc = 4
        nr = int(np.ceil(len(models) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(3.1 * nc, 3.0 * nr), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, m in zip(axes.ravel(), models):
            ax.axis("on")
            M = mats[m].values
            im = ax.imshow(M, vmin=-0.1, vmax=1, cmap="viridis")
            ax.set_title(m, fontsize=9)
            ax.set_xticks(range(len(species)), species, fontsize=6, rotation=45, ha="right")
            ax.set_yticks(range(len(species)), species, fontsize=6)
            for i in range(len(species)):
                for j in range(len(species)):
                    if not np.isnan(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                                color="w" if M[i, j] < 0.5 else "k")
        fig.supxlabel("test species", fontsize=8); fig.supylabel("train species", fontsize=8)
        fig.tight_layout()
        fig.savefig(results_path(cfg, "figures", f"fig_cross_species_mcc_{variant}.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)
    # transfer gap summary
    rows = []
    for m, M in figs["filtered"].items():
        v = M.values
        diag = np.nanmean(np.diag(v))
        off = np.nanmean(v[~np.eye(len(v), dtype=bool)])
        raw = figs["raw"][m].values
        rows.append(dict(model=m, MCC_within=diag, MCC_cross_raw=np.nanmean(raw[~np.eye(len(v), dtype=bool)]),
                         MCC_cross_filtered=off, gap=diag - off))
    save(pd.DataFrame(rows).round(3), cfg, "table3_transfer_gap", index=False)


def frozen_vs_ft(r, cfg):
    h = r[r.split == "homology"]
    rows = []
    for lm in ("dnabert2", "nt"):
        for kind in ("frozen", "ft"):
            m = f"{lm}_{kind}"
            g = h[h.model == m]
            if g.empty:
                continue
            w = g[g.eval_set == "test"]
            x = g[g.eval_set == "all_filtered"]
            rows.append(dict(model=m, seeds=g.seed.nunique(), within_MCC=ms(w.mcc), within_AUPRC=ms(w.auprc),
                             cross_MCC=ms(x.mcc), cross_AUPRC=ms(x.auprc)))
    if rows:
        save(pd.DataFrame(rows), cfg, "table4_frozen_vs_finetuned", index=False)


def fusion_ablation(r, cfg):
    h = r[r.split == "homology"]
    ms_ = [m for m in ("fusion", "fusion_concat", "fusion_onehot_only", "fusion_emb_only", "cnn") if m in set(h.model)]
    rows = []
    for m in ms_:
        g = h[h.model == m]
        rows.append(dict(model=m, within_MCC=ms(g[g.eval_set == "test"].mcc),
                         cross_MCC_filtered=ms(g[g.eval_set == "all_filtered"].mcc),
                         within_AUPRC=ms(g[g.eval_set == "test"].auprc)))
    if rows:
        save(pd.DataFrame(rows), cfg, "table5_fusion_ablation", index=False)


def gc_analysis(cfg, species, nbins=5):
    """Accuracy / FPR / FNR by GC-content bin on each species' own homology test set."""
    root = results_path(cfg, "preds")
    rows = []
    for sp in species:
        d = pd.read_csv(data_path(cfg, "processed", f"{sp}.csv"))
        te = (d.split_hom == "test").values
        gc, y = d.gc.values[te], d.label.values[te]
        edges = np.unique(np.quantile(gc, np.linspace(0, 1, nbins + 1)))
        b = np.clip(np.digitize(gc, edges[1:-1]), 0, len(edges) - 2)
        for f in sorted(root.glob(f"{sp}_homology_*_s*.npz")):
            model = f.stem[len(sp) + len("_homology_"):].rsplit("_s", 1)[0]
            p = np.load(f)[f"p_{sp}"][te]
            yhat = p >= 0.5
            for k in range(len(edges) - 1):
                m = b == k
                if m.sum() == 0:
                    continue
                pos, neg = m & (y == 1), m & (y == 0)
                rows.append(dict(species=sp, model=model, bin=k, gc_lo=edges[k], gc_hi=edges[k + 1], n=int(m.sum()),
                                 acc=(yhat[m] == y[m]).mean(),
                                 fnr=(~yhat[pos]).mean() if pos.sum() else np.nan,
                                 fpr=yhat[neg].mean() if neg.sum() else np.nan))
    if not rows:
        return
    g = pd.DataFrame(rows).groupby(["species", "model", "bin"]).mean(numeric_only=True).reset_index()
    g.round(3).to_csv(results_path(cfg, "tables", "gc_error_analysis.csv"), index=False)
    models = order(g.model.unique())
    show = [m for m in ("gc_logreg", "kmer_logreg", "cnn", "cnn_bilstm", "fusion", "dnabert2_frozen",
                        "nt_frozen", "dnabert2_ft", "nt_ft") if m in models]
    fig, axes = plt.subplots(1, len(species), figsize=(3.3 * len(species), 3.0), squeeze=False)
    for ax, sp in zip(axes[0], species):
        for m in show:
            q = g[(g.species == sp) & (g.model == m)]
            ax.plot(q.gc_lo + (q.gc_hi - q.gc_lo) / 2, q.acc, marker="o", ms=3, lw=1, label=m)
        ax.set_title(sp, fontsize=9); ax.set_xlabel("GC fraction (bin centre)", fontsize=8)
        ax.axhline(0.5, color="grey", lw=0.5, ls=":")
        ax.tick_params(labelsize=7)
    axes[0][0].set_ylabel("accuracy", fontsize=8)
    axes[0][-1].legend(fontsize=6, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(results_path(cfg, "figures", "fig_gc_error_analysis.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)
    r = pd.read_csv(results_path(cfg, "raw_results.csv"))
    species = [s for s in cfg["species"] if s in set(r.train_species)]
    full_table(r, cfg)
    split_inflation(r, cfg)
    cross_species(r, cfg, species)
    frozen_vs_ft(r, cfg)
    fusion_ablation(r, cfg)
    gc_analysis(cfg, species)
    print("tables ->", results_path(cfg, "tables", "x").parent)
    print("figures ->", results_path(cfg, "figures", "x").parent)


if __name__ == "__main__":
    main()

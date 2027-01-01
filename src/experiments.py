"""Step 2: train every model on every (species, split) and evaluate within- and cross-species.

    python -m src.experiments --config configs/default.yaml [--models cnn fusion] [--species human]

Resumable: finished runs are stored in results/raw_results.csv and skipped on re-run.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .features import gc_features, kmer_counts
from .lm import LMClassifier, get_embeddings, tokenize
from .metrics import METRICS, compute_metrics
from .models import build_model
from .trainer import finetune_lm, fit, predict, predict_lm
from .utils import (data_path, environment_report, get_device, load_config, results_path,
                    seq_to_idx, set_seed)

SPECS = {
    "gc_logreg": dict(kind="sk"),
    "kmer_logreg": dict(kind="sk"),
    "cnn": dict(kind="torch", arch="cnn"),
    "cnn_bilstm": dict(kind="torch", arch="cnn_bilstm"),
    "fusion": dict(kind="torch", arch="fusion", mode="gated", lm="fusion"),
    "fusion_concat": dict(kind="torch", arch="fusion", mode="concat", lm="fusion"),
    "fusion_onehot_only": dict(kind="torch", arch="fusion", mode="onehot_only", lm="fusion"),
    "fusion_emb_only": dict(kind="torch", arch="fusion", mode="emb_only", lm="fusion"),
    "dnabert2_frozen": dict(kind="torch", arch="embmlp", lm="dnabert2"),
    "nt_frozen": dict(kind="torch", arch="embmlp", lm="nt"),
    "dnabert2_ft": dict(kind="ft", lm="dnabert2"),
    "nt_ft": dict(kind="ft", lm="nt"),
}


class Data:
    """Loads all species once: sequences, labels, one-hot indices, cached embeddings, filters."""

    def __init__(self, cfg, species):
        self.cfg, self.species = cfg, species
        self.df = {sp: pd.read_csv(data_path(cfg, "processed", f"{sp}.csv")) for sp in species}
        self.idx = {sp: seq_to_idx(d.seq.tolist()) for sp, d in self.df.items()}
        self.emb, self.tok = {}, {}
        self.xmask = {}
        for a in species:
            for b in species:
                f = data_path(cfg, "processed", f"xfilter_{a}__{b}.npy")
                if a != b and f.exists():
                    self.xmask[(a, b)] = np.load(f)

    def embeddings(self, lm_key, sp):
        if (lm_key, sp) not in self.emb:
            self.emb[(lm_key, sp)] = get_embeddings(self.cfg, lm_key, sp, self.df[sp].seq.tolist())
        return self.emb[(lm_key, sp)]

    def tokens(self, lm_key, sp, tok):
        if (lm_key, sp) not in self.tok:
            c = self.cfg["lm"][lm_key]
            self.tok[(lm_key, sp)] = tokenize(tok, self.df[sp].seq.tolist(), c["max_len"])
        return self.tok[(lm_key, sp)]


def split_masks(d, split):
    col = "split_hom" if split == "homology" else "split_rand"
    return {s: (d[col] == s).values for s in ("train", "val", "test")}


def run_sklearn(name, data, train_sp, split):
    d = data.df[train_sp]
    m = split_masks(d, split)

    def feats(sp):
        idx = data.idx[sp]
        return gc_features(idx) if name == "gc_logreg" else kmer_counts(idx, 5)
    Xtr, ytr = feats(train_sp)[m["train"]], d.label.values[m["train"]]
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=300, C=1.0).fit(sc.transform(Xtr), ytr)
    return {sp: clf.predict_proba(sc.transform(feats(sp)))[:, 1] for sp in data.species}


def run_torch(spec, data, train_sp, split, seed, device, cfg):
    d, tcfg = data.df[train_sp], cfg["train"]
    m = split_masks(d, split)
    lm = cfg["fusion_lm"] if spec.get("lm") == "fusion" else spec.get("lm")

    def tensors(sp, mask=None):
        x = torch.from_numpy(data.idx[sp])
        e = torch.from_numpy(data.embeddings(lm, sp)) if lm else torch.zeros(len(x), 1)
        y = torch.tensor(data.df[sp].label.values, dtype=torch.float32)
        if mask is not None:
            x, e, y = x[mask], e[mask], y[mask]
        return x, e, y
    emb_dim = data.embeddings(lm, train_sp).shape[1] if lm else None
    set_seed(seed)
    model = build_model(spec["arch"], emb_dim, tcfg["dropout"], spec.get("mode", "gated"))
    model, best = fit(model, tensors(train_sp, m["train"]), tensors(train_sp, m["val"]), tcfg, device, seed)
    probs = {}
    for sp in data.species:
        if split == "random" and sp != train_sp:
            continue
        x, e, _ = tensors(sp)
        probs[sp] = predict(model, x, e, 512, device)
    if spec["arch"] == "fusion" and spec["mode"] == "gated" and model.last_gate is not None:
        print(f"    mean gate (weight on one-hot CNN stream): {model.last_gate:.3f}")
    return probs


def run_finetune(spec, data, train_sp, split, seed, device, cfg):
    fcfg, lm = cfg["ft"], spec["lm"]
    d = data.df[train_sp]
    m = split_masks(d, split)
    set_seed(seed)
    model = LMClassifier(cfg, lm)
    ids, mask = data.tokens(lm, train_sp, model.tok)
    y = torch.tensor(d.label.values, dtype=torch.float32)
    tr_idx = np.where(m["train"])[0]
    if len(tr_idx) > fcfg["max_train"]:
        tr_idx = np.random.default_rng(seed).choice(tr_idx, fcfg["max_train"], replace=False)
    va_idx = np.where(m["val"])[0]
    tr = (ids[tr_idx], mask[tr_idx], y[tr_idx])
    va = (ids[va_idx], mask[va_idx], y[va_idx])
    model, best = finetune_lm(model, tr, va, fcfg, device, seed)
    probs = {}
    for sp in data.species:
        if split == "random" and sp != train_sp:
            continue
        i2, m2 = data.tokens(lm, sp, model.tok)
        probs[sp] = predict_lm(model, i2, m2, 128, device)
    del model
    torch.cuda.empty_cache()
    return probs


def evaluate(probs, data, train_sp, split):
    rows = []
    d = data.df[train_sp]
    te = split_masks(d, split)["test"]
    base = dict(train_species=train_sp, split=split)

    def add(test_sp, eval_set, mask):
        y = data.df[test_sp].label.values[mask]
        r = dict(base, test_species=test_sp, eval_set=eval_set, n=int(mask.sum()), n_pos=int(y.sum()))
        r.update(compute_metrics(y, probs[test_sp][mask]))
        rows.append(r)
    add(train_sp, "test", te)
    if split == "homology":
        for sp in data.species:
            if sp == train_sp:
                continue
            add(sp, "all", np.ones(len(data.df[sp]), bool))
            if (train_sp, sp) in data.xmask:
                add(sp, "all_filtered", data.xmask[(train_sp, sp)])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--species", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    species = args.species or cfg["species"]
    models = args.models or cfg["models"]
    device = get_device()
    data = Data(cfg, cfg["species"])  # all species are needed as cross-species targets
    res_file = results_path(cfg, "raw_results.csv")
    done = set()
    if res_file.exists():
        r = pd.read_csv(res_file)
        done = set(zip(r.train_species, r.split, r.model, r.seed))
    results_path(cfg, "environment.txt").write_text(environment_report() + f"\ndevice {device}\n")
    with open(results_path(cfg, "config_used.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    print(f"device: {device}")

    for sp in species:
        for split in ("homology", "random"):
            for name in models:
                spec = SPECS[name]
                if split == "random" and name not in cfg["random_split_models"]:
                    continue
                seeds = cfg["ft"]["seeds"] if spec["kind"] == "ft" else cfg["seeds"]
                if spec["kind"] == "sk":
                    seeds = [0]  # deterministic
                for seed in seeds:
                    if (sp, split, name, seed) in done:
                        continue
                    t0 = time.time()
                    print(f"[{sp} | {split} | {name} | seed {seed}]")
                    if spec["kind"] == "sk":
                        probs = run_sklearn(name, data, sp, split)
                    elif spec["kind"] == "torch":
                        probs = run_torch(spec, data, sp, split, seed, device, cfg)
                    else:
                        probs = run_finetune(spec, data, sp, split, seed, device, cfg)
                    rows = evaluate(probs, data, sp, split)
                    for r in rows:
                        r.update(model=name, seed=seed)
                    own = [r for r in rows if r["eval_set"] == "test"][0]
                    print(f"    own-test MCC {own['mcc']:.3f} AUPRC {own['auprc']:.3f} ({time.time() - t0:.0f}s)")
                    np.savez_compressed(results_path(cfg, "preds", f"{sp}_{split}_{name}_s{seed}.npz"),
                                        **{f"p_{k}": v.astype(np.float32) for k, v in probs.items()})
                    pd.DataFrame(rows).to_csv(res_file, mode="a", header=not res_file.exists(), index=False)


if __name__ == "__main__":
    main()

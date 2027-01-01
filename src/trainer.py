"""Training / prediction loops (from-scratch models and full LM fine-tuning)."""
import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

from .utils import set_seed


@torch.no_grad()
def predict(model, x, e, bs, device):
    model.eval()
    out = []
    for s in range(0, len(x), bs):
        xb = x[s:s + bs].to(device)
        eb = e[s:s + bs].to(device)
        out.append(torch.sigmoid(model(xb, eb)).float().cpu())
    return torch.cat(out).numpy()


def fit(model, tr, va, tcfg, device, seed):
    """tr / va = (x_idx[long], emb[float], y[float]) tensors. Early stopping on val AUPRC."""
    set_seed(seed)
    model.to(device)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(*tr), batch_size=tcfg["batch_size"], shuffle=True, generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, bad = -1, None, 0
    for ep in range(tcfg["epochs"]):
        model.train()
        for xb, eb, yb in loader:
            xb, eb, yb = xb.to(device), eb.to(device), yb.to(device)
            opt.zero_grad()
            loss = lossf(model(xb, eb), yb)
            loss.backward()
            opt.step()
        pv = predict(model, va[0], va[1], 512, device)
        score = average_precision_score(va[2].numpy(), pv)
        if score > best:
            best, bad = score, 0
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model, best


@torch.no_grad()
def predict_lm(model, ids, mask, bs, device):
    model.eval()
    out = []
    for s in range(0, len(ids), bs):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            lo = model(ids[s:s + bs].to(device), mask[s:s + bs].to(device))
        out.append(torch.sigmoid(lo.float()).cpu())
    return torch.cat(out).numpy()


def finetune_lm(model, tr, va, fcfg, device, seed):
    """tr / va = (ids, mask, y). Full fine-tuning with fp16 autocast, model selection on val AUPRC."""
    set_seed(seed)
    model.to(device)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(*tr), batch_size=fcfg["batch_size"], shuffle=True, generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=fcfg["lr"], weight_decay=fcfg["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    lossf = nn.BCEWithLogitsLoss()
    best, best_state = -1, None
    for ep in range(fcfg["epochs"]):
        model.train()
        for ib, mb, yb in loader:
            ib, mb, yb = ib.to(device), mb.to(device), yb.to(device)
            opt.zero_grad()
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = lossf(model(ib, mb).float(), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        pv = predict_lm(model, va[0], va[1], 128, device)
        score = average_precision_score(va[2].numpy(), pv)
        print(f"    ft epoch {ep + 1}: val AUPRC {score:.4f}")
        if score > best:
            best = score
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    return model, best

import torch
from src.utils import load_config
from src.lm import load_backbone, tokenize, hidden_states, mean_pool

cfg = load_config(None)
seq = "ACGT" * 75   # 300 bp
for k in ["dnabert2", "nt"]:
    print("loading", k, "...")
    tok, model = load_backbone(cfg, k)
    model.cuda().eval()
    ids, mask = tokenize(tok, [seq] * 4, cfg["lm"][k]["max_len"])
    with torch.no_grad():
        h = hidden_states(k, model, ids.cuda(), mask.cuda())
        e = mean_pool(h.float(), mask.cuda())
    print(k, "OK  tokens:", tuple(ids.shape), " embedding:", tuple(e.shape))

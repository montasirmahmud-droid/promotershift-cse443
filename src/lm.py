"""DNA language models (DNABERT-2, Nucleotide Transformer): loading, frozen embedding
extraction (cached) and a fine-tunable classifier wrapper."""
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .features import kmer_counts
from .utils import data_path, get_device, seq_to_idx


def load_backbone(cfg, lm_key):
    from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer
    hf_id = cfg["lm"][lm_key]["hf_id"]
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    if lm_key == "nt":
        model = AutoModelForMaskedLM.from_pretrained(hf_id, trust_remote_code=True)
    else:
        # DNABERT-2: load its own model class directly (AutoModel fails on newer transformers)
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        config = AutoConfig.from_pretrained(hf_id, trust_remote_code=True)
        cls = get_class_from_dynamic_module("bert_layers.BertModel", hf_id)
        model = cls.from_pretrained(hf_id, config=config)
    return tok, model


def hidden_states(lm_key, model, ids, mask):
    """Last-layer token representations (B, T, H)."""
    if lm_key == "nt":
        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        return out.hidden_states[-1]
    out = model(input_ids=ids, attention_mask=mask)
    return out[0] if isinstance(out, (tuple, list)) else out.last_hidden_state


def mean_pool(h, mask):
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


def tokenize(tok, seqs, max_len):
    enc = tok(list(seqs), return_tensors="pt", padding="max_length", truncation=True, max_length=max_len)
    return enc["input_ids"], enc["attention_mask"]


class LMClassifier(nn.Module):
    """Backbone + mean pooling + linear head; fully fine-tuned."""

    def __init__(self, cfg, lm_key):
        super().__init__()
        self.lm_key = lm_key
        self.tok, self.backbone = load_backbone(cfg, lm_key)
        H = self.backbone.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(H, 1))

    def forward(self, ids, mask):
        h = hidden_states(self.lm_key, self.backbone, ids, mask)
        return self.head(mean_pool(h.float(), mask)).squeeze(-1)


@torch.no_grad()
def _hf_embed(cfg, lm_key, seqs):
    dev = get_device()
    tok, model = load_backbone(cfg, lm_key)
    model.to(dev).eval()
    c = cfg["lm"][lm_key]
    embs = []
    for s in tqdm(range(0, len(seqs), c["batch_size"]), desc=f"embed {lm_key}", leave=False):
        ids, mask = tokenize(tok, seqs[s:s + c["batch_size"]], c["max_len"])
        ids, mask = ids.to(dev), mask.to(dev)
        h = hidden_states(lm_key, model, ids, mask)
        embs.append(mean_pool(h.float(), mask).cpu().numpy())
    del model
    return np.concatenate(embs).astype(np.float32)


def _mock_embed(cfg, lm_key, seqs):
    """Deterministic fake 'embedding' (random projection of 4-mer counts). Smoke tests only."""
    x = kmer_counts(seq_to_idx(seqs), 4)
    rng = np.random.default_rng(1 if lm_key == "nt" else 2)
    W = rng.normal(size=(x.shape[1], cfg["mock_dim"])).astype(np.float32)
    return np.tanh(x @ W * 10).astype(np.float32)


def get_embeddings(cfg, lm_key, species, seqs):
    """Mean-pooled last-layer embedding for every sequence of a species (cached on disk)."""
    f = data_path(cfg, "embeddings", f"{cfg['lm_backend']}_{lm_key}_{species}.npy")
    if f.exists():
        return np.load(f)
    emb = _mock_embed(cfg, lm_key, seqs) if cfg["lm_backend"] == "mock" else _hf_embed(cfg, lm_key, seqs)
    np.save(f, emb)
    return emb

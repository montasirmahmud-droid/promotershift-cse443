"""Shared helpers: config loading, seeding, paths, environment report."""
import platform
import random
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def deep_update(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            deep_update(a[k], v)
        else:
            a[k] = v
    return a


def load_config(path=None):
    default = ROOT / "configs" / "default.yaml"
    with open(default, encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f)
    if path and Path(path).resolve() != default.resolve():
        with open(path, encoding="utf-8-sig") as f:
            deep_update(cfg, yaml.safe_load(f) or {})
    return cfg


def data_path(cfg, *sub):
    p = ROOT / cfg["paths"]["data_dir"] / Path(*sub)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def results_path(cfg, *sub):
    p = ROOT / cfg["paths"]["results_dir"] / Path(*sub)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def environment_report():
    import torch
    lines = [f"python {sys.version.split()[0]}", f"platform {platform.platform()}",
             f"numpy {np.__version__}", f"torch {torch.__version__}",
             f"cuda_available {torch.cuda.is_available()}"]
    if torch.cuda.is_available():
        lines.append(f"gpu {torch.cuda.get_device_name(0)}")
    try:
        import transformers, sklearn
        lines += [f"transformers {transformers.__version__}", f"sklearn {sklearn.__version__}"]
    except Exception:
        pass
    return "\n".join(lines)


def seq_to_idx(seqs):
    """List of ACGT strings (equal length) -> int8 array (N, L) with A,C,G,T = 0..3."""
    lut = np.full(256, 255, dtype=np.uint8)
    for i, c in enumerate(b"ACGT"):
        lut[c] = i
    arr = np.frombuffer("".join(seqs).encode(), dtype=np.uint8)
    out = lut[arr].reshape(len(seqs), -1)
    assert (out < 4).all(), "non-ACGT characters found"
    return out.astype(np.int64)


def gc_content(seq):
    return (seq.count("G") + seq.count("C")) / len(seq)

"""Models implemented for this study (CNN, CNN-BiLSTM, gated fusion, embedding MLP)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def onehot(x):
    return F.one_hot(x, 4).permute(0, 2, 1).float()  # (B, 4, L)


class ConvEncoder(nn.Module):
    def __init__(self, out=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(4, 64, 15, padding=7), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(3), nn.Dropout(dropout),
            nn.Conv1d(64, 128, 9, padding=4), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(3), nn.Dropout(dropout),
            nn.Conv1d(128, out, 5, padding=2), nn.BatchNorm1d(out), nn.ReLU())

    def forward(self, xo):
        return self.net(xo).max(-1).values  # global max pooling -> (B, out)


class CNN(nn.Module):
    def __init__(self, dropout=0.3, **_):
        super().__init__()
        self.enc = ConvEncoder(128, dropout)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x, e=None):
        return self.head(self.enc(onehot(x))).squeeze(-1)


class CNNBiLSTM(nn.Module):
    def __init__(self, dropout=0.3, **_):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(4, 64, 9, padding=4), nn.BatchNorm1d(64), nn.ReLU(),
                                  nn.MaxPool1d(2), nn.Dropout(dropout))
        self.lstm = nn.LSTM(64, 64, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x, e=None):
        h = self.conv(onehot(x)).transpose(1, 2)       # (B, T, 64)
        h, _ = self.lstm(h)                            # (B, T, 128)
        h = torch.cat([h.max(1).values, h.mean(1)], -1)
        return self.head(h).squeeze(-1)


class EmbMLP(nn.Module):
    """Frozen language-model embedding -> MLP head."""

    def __init__(self, emb_dim, dropout=0.3, **_):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(emb_dim), nn.Linear(emb_dim, 256), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(256, 1))

    def forward(self, x, e):
        return self.net(e).squeeze(-1)


class Fusion(nn.Module):
    """Our fusion model: one-hot CNN stream + frozen LM embedding stream.
    mode: gated (sigmoid gate mixes the two streams per feature), concat,
          onehot_only / emb_only (ablations using the same architecture)."""

    def __init__(self, emb_dim, mode="gated", hid=128, dropout=0.3, **_):
        super().__init__()
        self.mode = mode
        self.enc = ConvEncoder(hid, dropout)
        self.proj = nn.Sequential(nn.LayerNorm(emb_dim), nn.Linear(emb_dim, hid), nn.ReLU(), nn.Dropout(dropout))
        self.gate = nn.Linear(2 * hid, hid)
        d = 2 * hid if mode == "concat" else hid
        self.head = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))
        self.last_gate = None

    def forward(self, x, e):
        hc, he = self.enc(onehot(x)), self.proj(e)
        if self.mode == "gated":
            g = torch.sigmoid(self.gate(torch.cat([hc, he], -1)))
            self.last_gate = g.detach().mean().item()   # fraction of weight on the CNN stream
            h = g * hc + (1 - g) * he
        elif self.mode == "concat":
            h = torch.cat([hc, he], -1)
        elif self.mode == "onehot_only":
            h = hc
        else:
            h = he
        return self.head(h).squeeze(-1)


def build_model(arch, emb_dim=None, dropout=0.3, mode="gated"):
    if arch == "cnn":
        return CNN(dropout=dropout)
    if arch == "cnn_bilstm":
        return CNNBiLSTM(dropout=dropout)
    if arch == "embmlp":
        return EmbMLP(emb_dim, dropout)
    if arch == "fusion":
        return Fusion(emb_dim, mode=mode, dropout=dropout)
    raise ValueError(arch)

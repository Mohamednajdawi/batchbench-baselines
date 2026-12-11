"""Route-specific heads on DeepCellMorpho features (pure numpy/torch/sklearn, unit-testable).

Changes against the DeepCellMorpho-XS linear probe:
  1. Two heads instead of one 2,000-class probe: an 8-class head for positive controls
     (trained on every control image) and a 301-class head trained only on JUMP-Target
     plates, where labels are near-uniform, so the 70:1 control:target training prior
     never enters it.
  2. All nine public sources are used to fit (source 2 was only used for early stopping);
     the epoch count is fixed instead.
  3. Each head is an equal-weight ensemble of shrinkage LDA and 3 seeds of a
     label-smoothed, weight-decayed linear probe.
  4. Plates are routed by size with an EM recheck; each plate is then balanced with
     Sinkhorn OT (plate_ot.py).
"""

from __future__ import annotations

import os

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from torch.nn import functional as F

from plate_ot import _log_softmax_rows, control_share, load_label_sets, plate_groups, sinkhorn_columns

NUM_CLASSES = 2000
TARGET_MIN_IMAGES = 240
EPOCHS = int(os.environ.get("DP_EPOCHS", "12"))
SEEDS = tuple(int(s) for s in os.environ.get("DP_SEEDS", "0,1,2").split(","))
LR = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
BATCH = 1024
LDA_WEIGHT = float(os.environ.get("DP_LDA_WEIGHT", "0.5"))
OT_ITERS = int(os.environ.get("DP_OT_ITERS", "50"))
OT_STRENGTH = float(os.environ.get("DP_OT_STRENGTH", "1.0"))
RECHECK = 0.45


def plate_sizes(metadata) -> np.ndarray:
    sizes = np.zeros(len(metadata), dtype=np.int64)
    for rows in plate_groups(metadata):
        sizes[rows] = len(rows)
    return sizes


def _fit_linear(X, y, classes, seed, device):
    idx = np.searchsorted(classes, y)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    W = torch.nn.Linear(X.shape[1], len(classes)).to(device)
    opt = torch.optim.AdamW(W.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(idx)
    for _ in range(EPOCHS):
        for rows in torch.randperm(len(Xt), generator=g).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(W(Xt[rows].to(device)), yt[rows].to(device),
                                   label_smoothing=LABEL_SMOOTHING)
            loss.backward()
            opt.step()
    return W.eval()


class Head:
    """Equal-weight ensemble of shrinkage LDA and seeded linear probes over `classes`."""

    def __init__(self, classes, device):
        self.classes = np.asarray(classes)
        self.device = device

    def fit(self, X, y):
        keep = np.isin(y, self.classes)
        X, y = np.ascontiguousarray(X[keep], np.float32), y[keep]
        self.lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                              priors=np.full(len(self.classes), 1 / len(self.classes)))
        self.lda.fit(X, y)
        self.probes = [_fit_linear(X, y, self.classes, s, self.device) for s in SEEDS]
        # linear probes learn the training label frequencies; remove them
        counts = np.array([(y == c).sum() for c in self.classes], np.float64)
        self.log_prior = np.log(counts / counts.sum())
        return self

    @torch.inference_mode()
    def log_proba(self, X):
        X = np.ascontiguousarray(X, np.float32)
        lda = np.log(np.clip(self.lda.predict_proba(X), 1e-30, None))
        lin = np.zeros_like(lda)
        for W in self.probes:
            out = []
            for s in range(0, len(X), 4096):
                out.append(torch.log_softmax(W(torch.from_numpy(X[s:s + 4096]).to(self.device)), 1).cpu().numpy())
            lin += np.concatenate(out)
        lin = _log_softmax_rows(lin / len(self.probes) - self.log_prior)
        return _log_softmax_rows(LDA_WEIGHT * lda + (1 - LDA_WEIGHT) * lin)


def fit_and_predict(train_X, train_y, train_meta, test_X, test_meta, device="cpu"):
    """Returns (N_test, 2000) float32 scores."""
    target, poscon, _ = load_label_sets()
    is_ctrl_t = np.isin(target, poscon)
    tsize = plate_sizes(train_meta)
    ctrl_head = Head(poscon, device).fit(train_X, train_y)
    on_tgt = tsize >= TARGET_MIN_IMAGES
    tgt_head = Head(target, device).fit(train_X[on_tgt], train_y[on_tgt])
    ctrl_share_train = float(np.isin(train_y[on_tgt], poscon).mean())

    out = np.zeros((len(test_X), NUM_CLASSES), np.float32)
    for rows in plate_groups(test_meta):
        n = len(rows)
        route = "target" if n >= TARGET_MIN_IMAGES else "control"
        if route == "target":
            lq = tgt_head.log_proba(test_X[rows])
            if control_share(lq, is_ctrl_t, prior=max(ctrl_share_train, 1e-3)) > RECHECK:
                route = "control"
        if route == "control":
            labels, lq = poscon, ctrl_head.log_proba(test_X[rows])
        else:
            labels = target
        if OT_ITERS > 0 and n > 1:
            g = sinkhorn_columns(lq, np.full(len(labels), n / len(labels)), OT_ITERS, 1.0, OT_STRENGTH)
            lq = _log_softmax_rows(lq + g)
        out[np.ix_(rows, labels)] = np.exp(lq)
    return out

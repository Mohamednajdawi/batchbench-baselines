"""Plate-level post-processing for BatchBench predictions.

Three label-free steps that use only (source, batch, plate) identifiers, which
the evaluation server provides for every test image:

1. Plate-type routing. In every public source, plates with >= 240 images carry
   the JUMP-Target layout (301 distinct labels: 293 TARGET + 8 positive
   controls); smaller plates carry the 8 positive controls (4 wells each) plus
   rare compounds. Each image is scored only over its plate type's labels.
   An EM check on the model's own posteriors moves a large plate that looks
   like a control plate to the control route.

2. Prior correction. The network was trained with ~5,250 images per positive
   control and ~70 per TARGET compound. On a target plate every label occurs
   about once, so the training prior is divided out (power ``prior_alpha``).

3. Per-plate optimal transport. Labels are (roughly) balanced within a plate:
   ~1 image per label on target plates, 4 per positive control on control
   plates. Entropic OT (Sinkhorn) rebalances each plate's posterior matrix so
   column masses match that layout, then each image takes its row argmax.
   This is the per-plate "assignment" trick from Kaggle's Recursion Cellular
   Image Classification competition, softened because test plate sizes differ.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LABEL_SETS_PATH = Path(__file__).resolve().parent / "label_sets.json"
NUM_CLASSES = 2000


@dataclass
class PostConfig:
    target_min_images: int = 240     # plate size threshold for the target layout
    recheck_threshold: float = 0.45  # control share above which a big plate is rerouted
    prior_alpha: float = 1.0         # 0 = keep training prior, 1 = remove it fully
    ot_iters: int = 50               # Sinkhorn iterations; 0 disables OT
    ot_tau: float = 1.0              # temperature applied to log-posteriors before OT
    ot_strength: float = 1.0         # 0..1 interpolation of the column scaling (log domain)


def load_label_sets(path: Path = LABEL_SETS_PATH):
    with path.open() as f:
        d = json.load(f)
    target = np.asarray(d["target_plate_labels"], dtype=np.int64)
    poscon = np.asarray(d["poscon_labels"], dtype=np.int64)
    counts = np.asarray(d["target_plate_train_counts"], dtype=np.float64)
    return target, poscon, counts


def plate_groups(metadata) -> list[np.ndarray]:
    """Row indices for each distinct (source, batch, plate), in first-seen order."""
    keys: dict[tuple, list[int]] = {}
    for i, row in enumerate(metadata):
        keys.setdefault(tuple(str(x) for x in row), []).append(i)
    return [np.asarray(v, dtype=np.int64) for v in keys.values()]


def _log_softmax_rows(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def control_share(logq: np.ndarray, is_ctrl: np.ndarray, prior: float, iters: int = 50) -> float:
    """EM estimate of the fraction of a plate's images that are positive controls."""
    q = np.exp(logq)
    a = q[:, is_ctrl].sum(1) / max(prior, 1e-9)
    b = q[:, ~is_ctrl].sum(1) / max(1 - prior, 1e-9)
    share = prior
    for _ in range(iters):
        r = share * a / (share * a + (1 - share) * b + 1e-12)
        share = float(r.mean())
    return share


def sinkhorn_columns(logq: np.ndarray, col_mass: np.ndarray, iters: int, tau: float,
                     strength: float) -> np.ndarray:
    """Return log column scalings g so that rows of softmax(logq/tau + g) have
    column sums ~ col_mass (rows each sum to 1)."""
    s = logq / tau
    g = np.zeros(s.shape[1])
    logc = np.log(col_mass + 1e-12)
    for _ in range(iters):
        row = _log_softmax_rows(s + g)               # rows normalised
        colsum = np.logaddexp.reduce(row, axis=0)    # current column mass (log)
        g = g + (logc - colsum)
    return strength * g


def postprocess(probs: np.ndarray, metadata, cfg: PostConfig | None = None,
                return_debug: bool = False):
    """probs: (N, 2000) model probabilities in the original order.
    Returns (N, 2000) float32 scores whose row argmax is the final prediction."""
    cfg = cfg or PostConfig()
    target, poscon, tcounts = load_label_sets()
    is_ctrl_t = np.isin(target, poscon)
    log_prior_t = np.log(tcounts / tcounts.sum())
    train_ctrl_share = float(tcounts[is_ctrl_t].sum() / tcounts.sum())
    logp = np.log(np.clip(probs, 1e-30, None)).astype(np.float64)

    out = np.zeros((len(probs), NUM_CLASSES), dtype=np.float32)
    debug = []
    for rows in plate_groups(metadata):
        n = len(rows)
        route = "target" if n >= cfg.target_min_images else "control"
        share = None
        if route == "target":
            raw = _log_softmax_rows(logp[np.ix_(rows, target)])
            share = control_share(raw, is_ctrl_t, prior=train_ctrl_share)
            lq = _log_softmax_rows(raw - cfg.prior_alpha * log_prior_t)
            if share > cfg.recheck_threshold:
                route = "control"
        if route == "target":
            labels = target
            col_mass = np.full(len(labels), n / len(labels))
        else:
            labels = poscon
            lq = _log_softmax_rows(logp[np.ix_(rows, poscon)])
            col_mass = np.full(len(labels), n / len(labels))
        if cfg.ot_iters > 0 and n > 1:
            g = sinkhorn_columns(lq, col_mass, cfg.ot_iters, cfg.ot_tau, cfg.ot_strength)
            score = _log_softmax_rows(lq / cfg.ot_tau + g)
        else:
            score = lq
        out[np.ix_(rows, labels)] = np.exp(score).astype(np.float32)
        debug.append((n, route, share))
    return (out, debug) if return_debug else out


def _selftest() -> None:
    """Synthetic check: a plate whose images are all biased toward one wrong
    label is fixed by OT, and routing follows plate size."""
    rng = np.random.default_rng(0)
    target, poscon, counts = load_label_sets()
    train_bias = np.full(NUM_CLASSES, np.log(10.0))   # a trained net carries its label prior
    train_bias[target] = np.log(counts)
    # control plate: 32 images, 4 per poscon, model biased toward poscon[0]
    y = np.repeat(poscon, 4)
    logits = rng.normal(0, 1, (32, NUM_CLASSES))
    logits[np.arange(32), y] += 2.0
    logits[:, poscon[0]] += 2.2          # plate-level batch bias
    p = np.exp(_log_softmax_rows(logits))
    meta = [("s", "b", "p1")] * 32
    base = p[:, poscon].argmax(1)
    acc0 = (poscon[base] == y).mean()
    acc1 = (postprocess(p, meta).argmax(1) == y).mean()
    print(f"control plate: restricted argmax {acc0:.3f} -> OT {acc1:.3f}")
    assert acc1 > acc0
    # target plate: 320 images
    y = np.concatenate([target, rng.choice(target, 19)])
    logits = rng.normal(0, 1, (len(y), NUM_CLASSES)) + train_bias
    logits[np.arange(len(y)), y] += 6.0
    p = np.exp(_log_softmax_rows(logits))
    s, dbg = postprocess(p, [("s", "b", "p2")] * len(y), return_debug=True)
    print("target plate route:", dbg, "acc", (s.argmax(1) == y).mean())
    assert dbg[0][1] == "target"
    # a large plate of positive controls must be rerouted
    y = np.repeat(poscon, 40)
    logits = rng.normal(0, 1, (len(y), NUM_CLASSES)) + train_bias; logits[np.arange(len(y)), y] += 3.0
    s, dbg = postprocess(np.exp(_log_softmax_rows(logits)), [("s", "b", "p3")] * len(y), return_debug=True)
    print("big control plate:", dbg, "acc", (s.argmax(1) == y).mean())
    assert dbg[0][1] == "control"


if __name__ == "__main__":
    _selftest()


# ---------------------------------------------------------------------------
# Ensemble: hand-crafted-feature model (#3 entry, CC-BY-4.0) + CS-ARM-BN CNNs
# ---------------------------------------------------------------------------

@dataclass
class EnsembleConfig:
    cnn_weight_control: float = 0.5  # log-space weight of the CNN on control plates
    cnn_weight_target: float = 0.0   # #2's notes: a CNN adds ~nothing on target plates
    prior_alpha: float = 1.0         # prior correction for the CNN on target plates
    ot_iters: int = 50
    ot_tau: float = 1.0
    ot_strength: float = 1.0


def ensemble_postprocess(feat_probs: np.ndarray, cnn_probs: np.ndarray, metadata,
                         cfg: EnsembleConfig | None = None, return_debug: bool = False):
    """Combine the two models per plate, then balance each plate with OT.

    The feature model has already routed every plate (target layout or control
    layout, including its EM recheck); that routing is read back from where its
    probability mass lies and is used as authoritative."""
    cfg = cfg or EnsembleConfig()
    target, poscon, tcounts = load_label_sets()
    tgt_only = np.setdiff1d(target, poscon)
    log_prior_t = np.log(tcounts / tcounts.sum())
    lf = np.log(np.clip(feat_probs, 1e-30, None)).astype(np.float64)
    lc = np.log(np.clip(cnn_probs, 1e-30, None)).astype(np.float64)
    out = np.zeros((len(feat_probs), NUM_CLASSES), dtype=np.float32)
    debug = []
    for rows in plate_groups(metadata):
        n = len(rows)
        is_target = feat_probs[np.ix_(rows, tgt_only)].sum(1).mean() > 0.5
        if is_target:
            labels = target
            a = _log_softmax_rows(lf[np.ix_(rows, labels)])
            b = _log_softmax_rows(lc[np.ix_(rows, labels)] - cfg.prior_alpha * log_prior_t)
            w = cfg.cnn_weight_target
        else:
            labels = poscon
            a = _log_softmax_rows(lf[np.ix_(rows, labels)])
            b = _log_softmax_rows(lc[np.ix_(rows, labels)])
            w = cfg.cnn_weight_control
        lq = _log_softmax_rows((1 - w) * a + w * b)
        if cfg.ot_iters > 0 and n > 1:
            col_mass = np.full(len(labels), n / len(labels))
            g = sinkhorn_columns(lq, col_mass, cfg.ot_iters, cfg.ot_tau, cfg.ot_strength)
            lq = _log_softmax_rows(lq / cfg.ot_tau + g)
        out[np.ix_(rows, labels)] = np.exp(lq).astype(np.float32)
        debug.append((n, "target" if is_target else "control"))
    return (out, debug) if return_debug else out

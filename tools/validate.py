"""Held-out-source validation of the network + plate post-processing.

Step 1 (resumable, run repeatedly):  python tools/validate.py infer --seeds 0,42,645 --flips 1
   caches per-plate probabilities to data/cache/<seedtag>/<plate>.npy
Step 2:                              python tools/validate.py score
   prints POSCON / TARGET / REST and the private-test mix (0.36/0.55/0.09)
   for: raw argmax, routing only, + prior correction, + OT (grid).
"""
import argparse, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
D = ROOT / "data"


def load():
    imgs = np.load(D / "val_images.npy", mmap_mode="r")
    m = np.load(D / "val_meta.npz")
    meta = list(zip(m["source"], m["batch"], m["plate"]))
    y = np.load(D / "val_labels.npy")
    nimgs = np.load(D / "val_negcon_images.npy", mmap_mode="r")
    nm = np.load(D / "val_negcon_meta.npz")
    nmeta = list(zip(nm["source"], nm["batch"], nm["plate"]))
    return imgs, meta, y, nimgs, nmeta


def infer(a):
    import torch
    from submission import Submission, CHECKPOINTS, FLIPS
    torch.set_num_threads(max(1, torch.get_num_threads()))
    imgs, meta, y, nimgs, nmeta = load()
    seeds = [int(s) for s in a.seeds.split(",")]
    ck = [c for c in CHECKPOINTS if int(c.stem.split("_")[-1]) in seeds]
    flips = FLIPS[: a.flips]
    tag = f"s{'-'.join(map(str, seeds))}_f{a.flips}"
    out = D / "cache" / tag; out.mkdir(parents=True, exist_ok=True)
    sub = Submission(checkpoints=ck, flips=flips, post=None)
    plates = sorted(set(p for _, _, p in meta))
    t0 = time.time()
    for p in plates:
        f = out / f"{p}.npy"
        if f.exists():
            continue
        if time.time() - t0 > a.budget:
            print("budget reached; rerun to continue"); return
        r = np.array([i for i, m in enumerate(meta) if m[2] == p])
        nr = [i for i, m in enumerate(nmeta) if m[2] == p]
        probs = sub.network_probs(imgs[r], [meta[i] for i in r],
                                  nimgs[nr] if nr else nimgs[:0], [nmeta[i] for i in nr])
        np.save(f, np.concatenate([r[:, None].astype(np.float32), probs.astype(np.float32)], 1))
        print(f"{p}: {len(r)} imgs, {time.time() - t0:.0f}s", flush=True)
    print("done", tag)


def groups(y, meta):
    from plate_ot import load_label_sets
    tgt, pos, _ = load_label_sets()
    n_per = {}
    for m in meta: n_per[m[2]] = n_per.get(m[2], 0) + 1
    g = np.where(np.isin(y, pos), "poscon",
                 np.where([n_per[m[2]] >= 240 for m in meta], "target", "rest"))
    return g


def report(name, pred, y, g, mask):
    acc = {k: float((pred[mask & (g == k)] == y[mask & (g == k)]).mean()) if (mask & (g == k)).any() else float("nan")
           for k in ("poscon", "target", "rest")}
    mix = 0.36 * acc["poscon"] + 0.55 * acc["target"] + 0.09 * np.nan_to_num(acc["rest"])
    print(f"{name:42s} POSCON {acc['poscon']:.3f}  TARGET {acc['target']:.3f}  REST {acc['rest']:.3f}  mix {mix:.4f}")
    return mix


def score(a):
    from plate_ot import PostConfig, postprocess
    _, meta, y, _, _ = load()
    g = groups(y, meta)
    for tag_dir in sorted((D / "cache").iterdir()):
        P = np.full((len(y), 2000), np.nan, np.float32)
        for f in tag_dir.glob("*.npy"):
            z = np.load(f); P[z[:, 0].astype(int)] = z[:, 1:]
        mask = ~np.isnan(P[:, 0])
        P = np.nan_to_num(P)
        print(f"\n== {tag_dir.name}: {mask.sum()} images scored")
        report("raw argmax (2000 classes)", P.argmax(1), y, g, mask)
        m_meta = [m for m, k in zip(meta, mask) if k]
        Pm = P[mask]
        def run(name, **kw):
            s = np.zeros_like(P); s[mask] = postprocess(Pm, m_meta, PostConfig(**kw))
            return report(name, s.argmax(1), y, g, mask)
        run("routing only", prior_alpha=0.0, ot_iters=0)
        for al in (0.5, 1.0):
            run(f"routing + prior a={al}", prior_alpha=al, ot_iters=0)
        for al in (0.5, 1.0):
            for tau in (0.5, 1.0, 2.0):
                for st in (0.5, 1.0):
                    run(f"+OT a={al} tau={tau} str={st}", prior_alpha=al, ot_iters=50, ot_tau=tau, ot_strength=st)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["infer", "score"])
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--flips", type=int, default=1)
    ap.add_argument("--budget", type=float, default=540)
    a = ap.parse_args()
    infer(a) if a.cmd == "infer" else score(a)

"""Download a held-out-source subset of JUMPCP-2k-500 with HTTP range requests.

Writes data/val_images.npy (N,500,500,5 uint8), data/val_meta.npz, data/val_labels.npy.
Usage: python tools/fetch_source2.py --source source_2 --target-plates 8 --control-plates 60
"""
import argparse, io, os, sys, urllib.request
import numpy as np

BASE = "https://huggingface.co/datasets/ai-lab-jku/jumpcp-challenge-datasets/resolve/main/2k/500x500/"
IMG_BYTES = 500 * 500 * 5


def get(url, rng=None):
    req = urllib.request.Request(url)
    if rng:
        req.add_header("Range", f"bytes={rng[0]}-{rng[1] - 1}")
    tok = os.environ.get("HF_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="source_2")
    ap.add_argument("--target-plates", type=int, default=8)
    ap.add_argument("--control-plates", type=int, default=60)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = np.load(io.BytesIO(get(BASE + "train_data_metadata.npz")), allow_pickle=False)
    labels = np.load(io.BytesIO(get(BASE + "train_data_labels.npy")), allow_pickle=False)
    src, bat, pla = (meta[k].astype(str) for k in ("source_id", "batch_id", "plate_id"))
    head = get(BASE + "train_data_images.npy", (0, 4096))
    hlen = 10 + int.from_bytes(head[8:10], "little") if head[6] == 1 else 12 + int.from_bytes(head[8:12], "little")
    sel = np.flatnonzero(src == a.source)
    plates, counts = np.unique(pla[sel], return_counts=True)
    rng = np.random.default_rng(0)
    big = plates[counts >= 240]; small = plates[counts < 240]
    chosen = list(rng.choice(big, min(a.target_plates, len(big)), replace=False)) + \
             list(rng.choice(small, min(a.control_plates, len(small)), replace=False))
    idx = np.sort(sel[np.isin(pla[sel], chosen)])
    print(f"{len(idx)} images from {len(chosen)} plates ({a.source})", flush=True)
    out = np.lib.format.open_memmap(f"{a.out}/val_images.npy", "w+", np.uint8, (len(idx), 500, 500, 5))
    # coalesce contiguous runs into single range requests
    runs = np.split(np.arange(len(idx)), np.flatnonzero(np.diff(idx) != 1) + 1)
    for k, r in enumerate(runs):
        lo, hi = idx[r[0]], idx[r[-1]] + 1
        for c0 in range(lo, hi, 64):
            c1 = min(hi, c0 + 64)
            buf = get(BASE + "train_data_images.npy", (hlen + c0 * IMG_BYTES, hlen + c1 * IMG_BYTES))
            out[r[0] + (c0 - lo): r[0] + (c1 - lo)] = np.frombuffer(buf, np.uint8).reshape(-1, 500, 500, 5)
        print(f"run {k + 1}/{len(runs)}", flush=True)
    out.flush()
    np.savez(f"{a.out}/val_meta.npz", source=src[idx], batch=bat[idx], plate=pla[idx], index=idx)
    np.save(f"{a.out}/val_labels.npy", labels[idx])
    # negative controls of the same plates (32 per plate, as at evaluation time)
    NB = BASE.replace("2k/500x500/", "negcons/500x500/")
    nm = np.load(io.BytesIO(get(NB + "negcons_train_data_metadata.npz")), allow_pickle=False)
    print("negcon metadata keys:", list(nm.keys()), flush=True)
    key = lambda name: next(k for k in nm.keys() if name in k.lower())
    ns, nb_, npl = (nm[key(k)].astype(str) for k in ("source", "batch", "plate"))
    nidx = []
    for p in chosen:
        hits = np.flatnonzero((ns == a.source) & (npl == p))
        nidx.extend(hits[:32])
    nidx = np.sort(np.asarray(nidx, dtype=np.int64))
    nhead = get(NB + "negcons_train_data_images.npy", (0, 4096))
    nhlen = 10 + int.from_bytes(nhead[8:10], "little") if nhead[6] == 1 else 12 + int.from_bytes(nhead[8:12], "little")
    nout = np.lib.format.open_memmap(f"{a.out}/val_negcon_images.npy", "w+", np.uint8, (len(nidx), 500, 500, 5))
    for j, i in enumerate(nidx):
        nout[j] = np.frombuffer(get(NB + "negcons_train_data_images.npy",
                                    (nhlen + i * IMG_BYTES, nhlen + (i + 1) * IMG_BYTES)), np.uint8).reshape(500, 500, 5)
    nout.flush()
    np.savez(f"{a.out}/val_negcon_meta.npz", source=ns[nidx], batch=nb_[nidx], plate=npl[nidx])
    print(f"{len(nidx)} negative controls", flush=True)


if __name__ == "__main__":
    main()

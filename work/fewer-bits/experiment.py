"""How few bits per weight does a small image model need?

Trains a small convolutional network on MNIST, then rounds its weights to b bits in three ways and
measures accuracy on the 10,000 test images.  No retraining after rounding.

    python experiment.py --data DIR      # DIR holds the four MNIST .gz files

Needs numpy and torch.  About five minutes on a laptop CPU.  Writes results.json and model.json.
"""
import argparse, base64, gzip, json, pathlib, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--threads", type=int, default=3)
args = ap.parse_args(); DATA = pathlib.Path(args.data); torch.set_num_threads(args.threads); torch.manual_seed(0); np.random.seed(0)

def load(name, skip): return np.frombuffer(gzip.decompress((DATA / name).read_bytes()), np.uint8, offset=skip)
Xtr = load("train-images.gz", 16).reshape(-1, 1, 28, 28).astype(np.float32) / 255; ytr = load("train-labels.gz", 8).astype(np.int64)
Xte = load("test-images.gz", 16).reshape(-1, 1, 28, 28).astype(np.float32) / 255; yte = load("test-labels.gz", 8).astype(np.int64)
Xtr, ytr, Xte_t = torch.tensor(Xtr), torch.tensor(ytr), torch.tensor(Xte)

# 1 x 28 x 28 -> 8 x 12 x 12 -> 16 x 4 x 4 -> 32 -> 10
def init(*s): return (torch.randn(*s) * (2 / np.prod(s[1:])) ** 0.5).requires_grad_()
P = {"c1": init(8, 1, 5, 5), "c2": init(16, 8, 5, 5), "f1": init(32, 256), "f2": init(10, 32)}
B = {k: torch.zeros(v.shape[0], requires_grad=True) for k, v in P.items()}
def net(x, P, B):
    x = F.relu(F.conv2d(x, P["c1"], B["c1"], stride=2)); x = F.relu(F.conv2d(x, P["c2"], B["c2"], stride=2))
    x = F.relu(F.linear(x.flatten(1), P["f1"], B["f1"])); return F.linear(x, P["f2"], B["f2"])

def jitter(x):
    """Small random rotation, scaling and shift, so the model also copes with digits drawn by hand."""
    n = len(x); a = (torch.rand(n) - .5) * .5; s = 1 + (torch.rand(n) - .5) * .3; t = (torch.rand(n, 2) - .5) * .25
    M = torch.stack([torch.stack([a.cos() * s, -a.sin() * s, t[:, 0]], 1), torch.stack([a.sin() * s, a.cos() * s, t[:, 1]], 1)], 1)
    return F.grid_sample(x, F.affine_grid(M, x.shape, align_corners=False), align_corners=False)

params = list(P.values()) + list(B.values()); steps = args.epochs * (len(Xtr) // 128)
opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-3); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=steps)
t0 = time.time(); k = 0
for ep in range(args.epochs):
    for idx in torch.randperm(len(Xtr))[: (len(Xtr) // 128) * 128].view(-1, 128):
        loss = F.cross_entropy(net(jitter(Xtr[idx]), P, B), ytr[idx]); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); k += 1
    with torch.no_grad(): acc = (net(Xte_t, P, B).argmax(1).numpy() == yte).mean()
    print(f"epoch {ep + 1}  loss {loss.item():.3f}  test accuracy {acc:.4f}  {time.time() - t0:.0f}s", flush=True)

W = {k: v.detach().numpy().copy() for k, v in P.items()}; b = {k: v.detach().numpy().copy() for k, v in B.items()}
rnd = lambda x: np.floor(x + 0.5)           # same rounding rule as the page's JavaScript

def quant_row(w, bits, clip):
    """Symmetric rounding of one group of weights to `bits` bits.  clip is the largest value kept, as a share of the maximum."""
    if bits == 1: return np.where(w >= 0, 1.0, -1.0) * np.abs(w).mean()
    q = 2 ** (bits - 1) - 1; s = np.abs(w).max() * clip / q
    return w if s == 0 else np.clip(rnd(w / s), -q, q) * s
def quantize(w, bits, how):
    if how == "layer": return quant_row(w, bits, 1.0)
    out = np.empty_like(w)
    for i, row in enumerate(w):
        if how == "row" or bits == 1: out[i] = quant_row(row, bits, 1.0)
        else:                                # try 20 clipping points and keep the one with the least squared error
            out[i] = min((quant_row(row, bits, c) for c in np.arange(1, 21) / 20), key=lambda q: ((q - row) ** 2).sum())
    return out

def accuracy(Wq):
    with torch.no_grad(): z = net(Xte_t, {k: torch.tensor(v, dtype=torch.float32) for k, v in Wq.items()}, {k: torch.tensor(v) for k, v in b.items()}).numpy()
    return float((z.argmax(1) == yte).mean()), z
full, z_full = accuracy(W); nw = int(sum(v.size for v in W.values())); nb = int(sum(v.size for v in b.values()))
table = {h: {} for h in ("layer", "row", "clip")}; agree = {h: {} for h in table}
for h in table:
    for bits in range(1, 9):
        a, z = accuracy({k: quantize(v, bits, h) for k, v in W.items()})
        table[h][str(bits)] = round(a, 4); agree[h][str(bits)] = round(float((z.argmax(1) == z_full.argmax(1)).mean()), 4)
    print(h, table[h], flush=True)
rows = int(sum(v.shape[0] for v in W.values()))
size = {str(B_): (nw * B_ / 8 + nb * 4 + rows * 4) / 1024 for B_ in (*range(1, 9), 32)}
res = {"test_images": int(len(yte)), "weights": nw, "offsets": nb, "full_accuracy": round(full, 4), "accuracy": table, "agreement_with_full": agree, "size_kb": {k: round(v, 2) for k, v in size.items()}, "epochs": args.epochs}
(HERE / "results.json").write_text(json.dumps(res, indent=1))
# the page runs the same model in the browser, so it needs the weights and a few test digits
rng = np.random.default_rng(1); pickd = np.concatenate([rng.choice(np.where(yte == d)[0], 4, replace=False) for d in range(10)])
check = {f"{h}{bits}": [int(v) for v in accuracy({k: quantize(v, bits, h) for k, v in W.items()})[1][pickd].argmax(1)] for h in table for bits in (1, 2, 3, 4, 8)}
enc = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
(HERE / "model.json").write_text(json.dumps({"W": {k: enc(v.astype("<f4")) for k, v in W.items()}, "b": {k: enc(v.astype("<f4")) for k, v in b.items()},
    "img": enc((Xte[pickd, 0] * 255 + .5).astype(np.uint8)), "lab": [int(v) for v in yte[pickd]], "check": check}))
print("full", full, "weights", nw, "wrote results.json and model.json")

"""Search for a loading rule that beats the textbook ones, and watch what happens when the score is wrong.

Boxes arrive one at a time and each must go on a truck at once (online bin packing).  A rule is a table:
how much it likes to leave a gap of each size.  The search changes the table at random, keeps a change when
the score improves, and never sees the test loads.

    python experiment.py        # numpy only, about two minutes

The idea of searching over programs with an automatic score comes from FunSearch, AlphaEvolve and the open
projects ShinkaEvolve and OpenEvolve.  Those use a language model to propose code.  This uses random changes.
"""
import json, pathlib, time
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
CAP, BOXES, OPEN = 100, 500, 100
SIZES = np.array([12, 18, 23, 29, 34, 41, 47, 52]); MIX = np.array([.10, .14, .14, .16, .16, .12, .10, .08])

def loads(n, seed): return np.random.default_rng(seed).choice(SIZES, (n, BOXES), p=MIX / MIX.sum())

def pack(items, table):
    """items: (loads, boxes).  table[g] is the score for leaving gap g after loading.  A new truck scores 0.
    Trucks with the same space left are interchangeable, so the state is a count of open trucks by space left.
    Returns trucks used, and the mean fill of trucks that no later box could still fit on."""
    m, n = items.shape; cnt = np.zeros((m, CAP + 1), int); used = np.zeros(m, int); rows = np.arange(m); tab = np.where(np.isfinite(table), table, -1e9)
    pad = {int(s): np.concatenate([np.full(s, -1e9), tab[: CAP + 1 - s]]) for s in SIZES}; look = np.zeros((CAP + 1, CAP + 1))
    for s, v in pad.items(): look[s] = v                        # look[s][l] = score for putting a box of size s where l is left
    for j in range(n):
        s = items[:, j]; sc = np.where(cnt > 0, look[s], -1e9); k = sc.argmax(1); new = sc[rows, k] < 0
        k = np.where(new, CAP, k); used += new; cnt[rows[~new], k[~new]] -= 1; cnt[rows, k - s] += 1
    closed = cnt[:, : SIZES.min()]; fill = np.where(closed.sum(1) > 0, (closed * (CAP - np.arange(SIZES.min()))).sum(1) / np.maximum(closed.sum(1), 1) / CAP, 0)
    return used, fill

G = np.arange(CAP + 1)
best_fit = 1 - G / 200.0                       # always prefer the smallest gap
worst_fit = 0.1 + G / 200.0                    # always prefer the largest gap
def first_fit(items):
    out = []
    for row in items:
        left = []
        for s in row:
            for i, l in enumerate(left):
                if l >= s: left[i] -= s; break
            else: left.append(CAP - s)
        out.append(len(left))
    return np.array(out)

def search(items, score, steps, seed, start):
    r = np.random.default_rng(seed); t = start.copy(); cur = score(items, t); hist = [(0, cur)]
    for i in range(1, steps + 1):
        c = t.copy()
        if r.random() < .5:                   # move one stretch of gaps up or down
            a = r.integers(0, CAP); b = min(CAP + 1, a + r.integers(1, 14)); c[a:b] += r.normal(0, .6)
        else: c[r.integers(0, CAP + 1)] += r.normal(0, 1.0)
        v = score(items, c)
        if v <= cur:
            if v < cur: hist.append((i, v))
            t, cur = c, v
    return t, hist

if __name__ == "__main__":
    t0 = time.time(); train, test = loads(24, 1), loads(400, 2); lb = lambda it: np.ceil(it.sum(1) / CAP)
    trucks = lambda it, t: float(pack(it, t)[0].mean())
    runs = []
    for seed in range(4):
        t, h = search(train, trucks, 2500, seed, best_fit); runs.append((trucks(train, t), seed, t, h)); print("seed", seed, "train", runs[-1][0], "test", trucks(test, t), f"{time.time()-t0:.0f}s", flush=True)
    runs.sort(key=lambda r: r[0]); tr, seed, table, hist = runs[0]
    used = {"first fit": first_fit(test), "best fit": pack(test, best_fit)[0], "worst fit": pack(test, worst_fit)[0], "found rule": pack(test, table)[0]}
    floor = lb(test); d = used["best fit"] - used["found rule"]
    # the flawed score: reward how full the finished trucks are, and forget to charge for the unfinished ones
    flawed = lambda it, t: -float(pack(it, t)[1].mean())
    gt, gh = search(train, flawed, 2500, 0, best_fit); gu, gf = pack(test, gt)
    res = dict(cap=CAP, boxes=BOXES, sizes=SIZES.tolist(), mix=MIX.tolist(), test_loads=len(test), train_loads=len(train), steps=2500,
        trucks={k: round(float(v.mean()), 2) for k, v in used.items()}, floor=round(float(floor.mean()), 2),
        over_floor={k: round(float((v / floor - 1).mean()), 4) for k, v in used.items()},
        saved_vs_best=round(float(d.mean()), 2), saved_se=round(float(d.std(ddof=1) / len(d) ** .5), 3), wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
        train_trucks=round(tr, 2), train_best_fit=round(trucks(train, best_fit), 2), test_by_seed=[round(trucks(test, r[2]), 2) for r in runs],
        history=[[int(i), round(v, 3)] for i, v in hist], table=[round(float(v), 3) for v in table],
        flawed=dict(fill=round(float(gf.mean()), 4), best_fit_fill=round(float(pack(test, best_fit)[1].mean()), 4), trucks=round(float(gu.mean()), 2), table=[round(float(v), 3) for v in gt], history=[[int(i), round(-v, 4)] for i, v in gh]))
    (HERE / "results.json").write_text(json.dumps(res)); print(json.dumps({k: v for k, v in res.items() if k not in ("table", "history", "flawed")}, indent=1)); print("flawed", {k: v for k, v in res["flawed"].items() if k not in ("table", "history")}, f"{time.time()-t0:.0f}s")

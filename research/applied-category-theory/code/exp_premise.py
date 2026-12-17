"""Section 26.  Can the citations of a proof predict the one that was hidden?

One citation is hidden from each of the last theorems in Metamath's set.mm.  Three rankings try
to find it among everything stated earlier in the file:

    popular    the statements cited most often so far
    neighbors  statements cited by earlier proofs that share citations with this one
    weighted   the same, but a shared citation counts less when many proofs use it

    python exp_premise.py path/to/set.mm
"""
import json, pathlib, random, sys
import numpy as np
import scipy.sparse as sp
import setmm

HERE = pathlib.Path(__file__).resolve().parent
KS = [1, 5, 10, 20, 50, 100]

def main(path, n_test=2000, seed=0):
    names, kind, stmt, deps, _ = setmm.parse(path)
    usable = {n for n in names if kind[n] in ("axiom", "definition", "theorem", "other")}
    pos = {n: i for i, n in enumerate(names)}
    proofs = [n for n in names if kind[n] == "theorem"]
    cites = {n: [pos[d] for d in deps[n] if d in usable] for n in proofs}
    test = [n for n in proofs[-12000:] if len(cites[n]) >= 4]
    r = random.Random(seed)
    test = sorted(r.sample(test, n_test), key=pos.get)
    rows = [pos[n] for n in proofs for _ in cites[n]]
    cols = [c for n in proofs for c in cites[n]]
    N = len(names)
    A = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(N, N))
    hits = {m: np.zeros(len(KS)) for m in ("popular", "neighbors", "weighted")}
    ranks = {m: [] for m in hits}
    uses = np.zeros(N)                       # citations so far, kept up to date as the file is read
    order = iter(proofs); done = -1
    for t in test:
        for p in order:
            if p == t: break
            uses[cites[p]] += 1
        i = pos[t]
        hidden = r.choice(cites[t]); known = [c for c in cites[t] if c != hidden]
        past = A[:i]
        idf = np.log((1 + i) / (1 + uses[known]))
        scores = {"popular": uses.copy()}
        for m, w in (("neighbors", np.ones(len(known))), ("weighted", idf)):
            q = np.zeros(N, np.float32); q[known] = w
            sim = past @ q
            size = np.sqrt(np.asarray(past.sum(1)).ravel() + 1)
            sim = sim / size
            top = np.argpartition(-sim, 100)[:100]; top = top[sim[top] > 0]
            s = np.zeros(N)
            for j in top: s[A.indices[A.indptr[j]:A.indptr[j + 1]]] += sim[j]
            scores[m] = s + 1e-9 * uses      # ties are broken by popularity
        for m, s in scores.items():
            s[known] = -1; s[i:] = -1
            rank = int((s > s[hidden]).sum()) + 1
            ranks[m].append(rank)
            hits[m] += [rank <= k for k in KS]
        uses[cites[t]] += 1
    out = {"tests": n_test, "candidates_median": int(np.median([pos[t] for t in test])), "k": KS,
           "recall": {m: [round(float(x) / n_test, 4) for x in h] for m, h in hits.items()},
           "median_rank": {m: float(np.median(v)) for m, v in ranks.items()},
           "hidden_uses_median": None}
    d = np.array([a <= 10 for a in ranks["weighted"]], float) - np.array([a <= 10 for a in ranks["popular"]], float)
    g = np.random.default_rng(1)
    b = [d[g.integers(0, n_test, n_test)].mean() for _ in range(2000)]
    out["weighted_minus_popular_at_10"] = [round(float(d.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
    d = np.array([a <= 10 for a in ranks["weighted"]], float) - np.array([a <= 10 for a in ranks["neighbors"]], float)
    b = [d[g.integers(0, n_test, n_test)].mean() for _ in range(2000)]
    out["weighted_minus_neighbors_at_10"] = [round(float(d.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
    del out["hidden_uses_median"]
    (HERE / "results/premise.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main(sys.argv[1])

"""How often does a semantic cache return an answer to a different question?

Replays the 13,083 customer questions of Banking77 in random order through a cache that reuses an old answer
when a new question is close enough to one already answered.  Two questions count as the same request when the
data set's own labels give them the same intent (77 intents), so a hit on a different intent is a wrong answer.

    python experiment.py --emb b77_emb.npy --meta b77_meta.npy      # numpy only, about three minutes

The embeddings are sentence-transformers/all-MiniLM-L6-v2, normalized, in the order of train.csv then test.csv.
Two policies:
  fixed    : one similarity threshold for every stored answer (the usual setting in caching libraries)
  verified : every stored answer keeps its own record of checked outcomes and is reused only when the
             estimated chance of a wrong answer is under the limit, otherwise the model is called and the
             outcome is recorded.  A simplified version of the idea in vCache (arXiv 2502.03771).
"""
import argparse, json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--emb", required=True); ap.add_argument("--meta", required=True); a = ap.parse_args()
E = np.load(a.emb); M = np.load(a.meta); text, intent = M[:, 1], M[:, 2]; ids = {c: i for i, c in enumerate(sorted(set(intent)))}; Y = np.array([ids[c] for c in intent]); N = len(Y)

def stream(seed): return np.random.default_rng(seed).permutation(N)

def fixed(order, t):
    """Nearest stored question; reuse its answer when the similarity is at least t."""
    S = np.zeros_like(E); ys = np.zeros(N, int); m = hit = wrong = 0
    for i in order:
        if m:
            s = S[:m] @ E[i]; j = int(s.argmax())
            if s[j] >= t: hit += 1; wrong += ys[j] != Y[i]; continue
        S[m] = E[i]; ys[m] = Y[i]; m += 1
    return hit / N, (wrong / hit if hit else 0.0), wrong / N, m

GRID = np.linspace(0.5, 1.0, 51); SLOPE = 25.0
def verified(order, delta, seed):
    """Per stored answer: a likelihood over where its own cut-off lies, updated from checked outcomes.
    Reuse only if the chance of a wrong answer, averaged over that uncertainty, is at most delta."""
    S = np.zeros_like(E); ys = np.zeros(N, int); LL = np.zeros((N, len(GRID))); cnt = np.zeros(N, int); m = hit = wrong = 0
    for i in order:
        if m:
            s = S[:m] @ E[i]; j = int(s.argmax()); p = 1 / (1 + np.exp(-SLOPE * (s[j] - GRID)))      # chance it is the same request, for each cut-off
            if cnt[j] >= 2:
                w = np.exp(LL[j] - LL[j].max()); w /= w.sum()
                if 1 - float(w @ p) <= delta: hit += 1; wrong += ys[j] != Y[i]; continue
            same = ys[j] == Y[i]; LL[j] += np.log(np.clip(p if same else 1 - p, 1e-9, 1)); cnt[j] += 1
            if same: continue                                       # model was called, the stored answer was right, nothing new to store
        S[m] = E[i]; ys[m] = Y[i]; m += 1
    return hit / N, (wrong / hit if hit else 0.0), wrong / N, m

T = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]; orders = [stream(s) for s in range(3)]
avg = lambda rows: dict(zip(("hit", "wrong_of_hits", "wrong_of_all", "stored"), [round(float(np.mean(c)), 4) for c in zip(*rows)]))
res = {"questions": N, "intents": len(ids), "orders": 3, "fixed": {}, "verified": {}}
for t in T: res["fixed"][f"{t:.2f}"] = avg([fixed(o, t) for o in orders]); print(t, res["fixed"][f"{t:.2f}"], flush=True)
for d in (0.01, 0.02, 0.05, 0.10): res["verified"][str(d)] = avg([verified(o, d, 0) for o in orders]); print("verified", d, res["verified"][str(d)], flush=True)
# real pairs to show: close questions with different intents, and far ones with the same intent
r = np.random.default_rng(0); sub = r.choice(N, 5000, replace=False); Z = E[sub] @ E[sub].T; np.fill_diagonal(Z, -1); Z = np.triu(Z); pairs = []
iu = np.argwhere(Z > 0.45); sim = Z[iu[:, 0], iu[:, 1]]; same = Y[sub[iu[:, 0]]] == Y[sub[iu[:, 1]]]
res["pairs_above"] = {f"{t:.2f}": dict(pairs=int((sim >= t).sum()), different=round(float((~same[sim >= t]).mean()), 4)) for t in T}
for lo in np.arange(0.55, 0.97, 0.02):
    for want in (True, False):
        k = np.where((sim >= lo) & (sim < lo + 0.02) & (same == want))[0]
        if len(k):
            for q in r.choice(k, min(3, len(k)), replace=False):
                i, j = sub[iu[q]]
                if max(len(text[i]), len(text[j])) < 95: pairs.append([round(float(sim[q]), 3), str(text[i]), str(text[j]), int(want), str(intent[i]).replace("_", " "), str(intent[j]).replace("_", " ")])
res["pairs"] = sorted(pairs, key=lambda p: -p[0])
(HERE / "results.json").write_text(json.dumps(res, indent=0, ensure_ascii=False), encoding="utf-8"); print(len(res["pairs"]), "example pairs")

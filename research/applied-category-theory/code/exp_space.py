"""Section 5.  Looking alike against being reachable, for every pair of short words under small rule sets.

Every rule set here keeps some weighted count of letters fixed (for AA ↔ B, an A weighs 1 and a B weighs 2).
Two words with different weights cannot be connected, so the weight is a check that costs almost nothing.
"""
import itertools, json, pathlib
import numpy as np
from scipy.stats import spearmanr
from rewriting import both_ways, distances, neighbours
HERE = pathlib.Path(__file__).resolve().parent

def edit(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1): q.append(min(q[-1] + 1, p[j] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]

def weights(rules):
    """Integer weights (a, b) that every rule preserves.  Two independent ones when the rule only reorders letters."""
    diff = {(l.count("A") - r.count("A"), l.count("B") - r.count("B")) for l, r in rules} - {(0, 0)}
    if not diff: return [(1, 0), (0, 1)]
    (x, y), *rest = sorted(diff)
    assert all(x * q == y * p for p, q in rest); g = np.gcd(x, y); a, b = -y // g, x // g
    return [(int(a), int(b)) if (a, b) > (0, 0) else (int(-a), int(-b))]

def main(maxword=6, room=9):
    W = ["".join(w) for n in range(1, maxword + 1) for w in itertools.product("AB", repeat=n)]; out = []
    sets = {"AA ↔ B": [("AA", "B")], "AB ↔ BA": [("AB", "BA")], "AB ↔ B": [("AB", "B")], "BA ↔ AAB": [("BA", "AAB")], "ABA ↔ BB": [("ABA", "BB")], "AAB ↔ BBA": [("AAB", "BBA")]}
    for name, r in sets.items():
        R = both_ways(r); D = {w: distances(w, R, room) for w in W}; rows = []
        for a, b in itertools.combinations(W, 2): rows.append((edit(a, b), D[a].get(b, -1)))
        e, d = np.array(rows).T; reach = d >= 0; ws = weights(r)
        agree = np.array([all(a.count("A") * p + a.count("B") * q == b.count("A") * p + b.count("B") * q for p, q in ws) for a, b in itertools.combinations(W, 2)])
        assert not (reach & ~agree).any()
        out.append({"rules": name, "words": len(W), "pairs": len(rows), "reachable": float(reach.mean()), "weights": ws, "unreachable": int((~reach).sum()), "unreachable_rejected": int((~reach & ~agree).sum()),
                    "nearest_reachable": float(np.mean([reach[i] for i in np.flatnonzero(e == 1)])),
                    "reachable_by_edit": {int(k): [int((reach & (e == k)).sum()), int((e == k).sum())] for k in range(1, maxword + 1)},
                    "one_step_pairs": int((d == 1).sum()), "one_step_mean_edit": float(e[d == 1].mean()) if (d == 1).any() else None,
                    "spearman_among_reachable": float(spearmanr(e[reach], d[reach]).statistic) if reach.sum() > 2 else None})
        print(out[-1], flush=True)
    (HERE / "results/space.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

if __name__ == "__main__": main()

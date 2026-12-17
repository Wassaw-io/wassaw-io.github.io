"""Sections 16 and 17.  Which small laws imply which?  Proofs give a lower bound, finite models an upper bound."""
import json, pathlib, time
import numpy as np
from magma import Bounded, all_tables, laws, leaves, ops, satisfied, show
HERE = pathlib.Path(__file__).resolve().parent

def main():
    L = laws(2); n = len(L); out = {"laws": [f"{show(l)} = {show(r)}" for l, r in L], "n": n}
    sat = {k: np.array([satisfied(x, all_tables(k), k) for x in L]) for k in (1, 2, 3)}
    not_refuted = {k: np.array([[not (sat[k][a] & ~sat[k][b]).any() for b in range(n)] for a in range(n)]) for k in (2, 3)}
    not_refuted[3] &= not_refuted[2]
    out["not_refuted"] = {"1": n * n, "2": int(not_refuted[2].sum()), "3": int(not_refuted[3].sum())}
    proved = {}
    for size in (2, 3, 4):
        t = time.time(); P = np.zeros((n, n), bool)
        B = Bounded(4, size) if size < 4 else Bounded(3, size)
        for a, law in enumerate(L):
            same = B.close(law)
            for b, (l, r) in enumerate(L):
                if max(leaves(l) + leaves(r)) < B.k: P[a, b] = same(l, r)
        if size == 4: P |= proved[3]
        proved[size] = P; print("size", size, int(P.sum()), f"{time.time() - t:.0f} s", flush=True)
    out["proved"] = {str(k): int(v.sum()) for k, v in proved.items()}
    open_ = not_refuted[3] & ~proved[4]
    assert not (proved[4] & ~not_refuted[3]).any(), "a proof and a counterexample for the same pair"
    out["open"] = [[int(a), int(b)] for a, b in zip(*np.nonzero(open_))]
    out["matrix"] = ["".join("P" if proved[2][a, b] else "p" if proved[4][a, b] else "?" if not_refuted[3][a, b] else "r" if not_refuted[2][a, b] else "R" for b in range(n)) for a in range(n)]
    out["models2"] = [[int(i) for i in np.flatnonzero(sat[2][a])] for a in range(n)]; out["count3"] = [int(x) for x in sat[3].sum(1)]
    (HERE / "results/bracketing.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: v for k, v in out.items() if k in ("n", "not_refuted", "proved")}, "open", len(out["open"]), [(out["laws"][a], out["laws"][b]) for a, b in out["open"][:8]])

if __name__ == "__main__": main()

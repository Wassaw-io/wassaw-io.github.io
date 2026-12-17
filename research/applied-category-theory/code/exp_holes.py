"""Section 18.  Counting proofs, and counting kinds of proof, under two ideas of sameness."""
import itertools, json, pathlib
import numpy as np
from rewriting import both_ways, shortest_paths, path_classes
HERE = pathlib.Path(__file__).resolve().parent

def one_word_apart(paths):
    par = list(range(len(paths)))
    def find(i):
        while par[i] != i: i = par[i]
        return i
    for i, j in itertools.combinations(range(len(paths)), 2):
        if len(paths[i]) == len(paths[j]) and sum(a != b for a, b in zip(paths[i], paths[j])) == 1: par[find(i)] = find(j)
    return len({find(i) for i in range(len(paths))}), [find(i) for i in range(len(paths))]

def hanoi(n, pegs=3):
    V = list(itertools.product(range(pegs), repeat=n)); E = set()
    for s in V:
        for p in range(pegs):
            on = [d for d in range(n) if s[d] == p]
            if not on: continue
            d = min(on)
            for q in range(pegs):
                if q != p and not any(s[e] == q for e in range(d)): E.add(tuple(sorted((s, s[:d] + (q,) + s[d + 1:]))))
    return V, sorted(E)

def loops_left(V, E, smallest_only=True):
    """Independent loops in the game graph, before and after filling the triangles where only the smallest disk moves."""
    ix = {v: i for i, v in enumerate(V)}; ei = {e: i for i, e in enumerate(E)}
    b1 = len(E) - len(V) + 1; tri = []
    for rest in itertools.product(range(3), repeat=len(V[0]) - 1):
        t = [(p,) + rest for p in range(3)]; tri.append([ei[tuple(sorted(x))] for x in itertools.combinations(t, 2)])
    M = np.zeros((len(E), len(tri)))
    for k, (a, b, c) in enumerate(tri):
        M[a, k], M[b, k], M[c, k] = 1, -1, 1
    return b1, b1 - np.linalg.matrix_rank(M)

if __name__ == "__main__":
    out = {"strings": []}
    for name, R, s, t in (("{A ↔ BBB, BB ↔ A}", both_ways([("A", "BBB"), ("BB", "A")]), "A", "ABA"), ("{A → AA, A → BAAB}", [("A", "AA"), ("A", "BAAB")], "A", "BAABAABAAB")):
        p = shortest_paths(s, t, R, 10); a, ca = path_classes(p, R); b, cb = one_word_apart(p)
        out["strings"].append({"rules": name, "from": s, "to": t, "steps": len(p[0]) - 1, "paths": ["→".join(x) for x in p], "swap_classes": a, "swap": ca, "one_word_classes": b, "one_word": cb})
        print(name, s, t, "paths", len(p), "steps", len(p[0]) - 1, "kinds by swapping independent steps", a, "kinds by changing one word at a time", b)
    for n in (2, 3, 4, 5):
        V, E = hanoi(n); b1, left = loops_left(V, E); out.setdefault("hanoi", []).append({"disks": n, "states": len(V), "moves": len(E), "loops": int(b1), "loops_after_filling": int(left)}); print(out["hanoi"][-1])
    (HERE / "results/holes.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

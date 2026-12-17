"""Section 8.  Adding lemmas makes proofs shorter and searches wider.  How many are worth keeping?"""
import collections, itertools, json, pathlib, random
from rewriting import both_ways, distances, neighbours
HERE = pathlib.Path(__file__).resolve().parent

def expanded(s, t, rules, maxlen):
    """Distance, and the number of words a breadth-first search opens before it meets t."""
    d, q, n = {s: 0}, collections.deque([s]), 0
    while q:
        w = q.popleft(); n += 1
        if w == t: return d[w], n
        for v in sorted(neighbours(w, rules, maxlen)):
            if v not in d: d[v] = d[w] + 1; q.append(v)
    return None, n

def deepening(s, t, rules, maxlen, L):
    """Choices looked at by a search that remembers nothing: branching factor along the way, multiplied out."""
    tot, w = 1.0, s
    back = distances(t, [(b, a) for a, b in rules], maxlen)
    while w != t:
        nb = sorted(neighbours(w, rules, maxlen)); tot *= max(1, len(nb)); w = min((v for v in nb if v in back), key=lambda v: (back[v], v))
    return tot

def main(maxlen=9, seed=4):
    base = [("A", "AB"), ("BB", "A")]; R = both_ways(base); r = random.Random(seed)
    words = ["".join(w) for n in range(1, 7) for w in itertools.product("AB", repeat=n)]
    D = {w: distances(w, R, maxlen) for w in words}
    pool = [(a, b) for a in words for b in words if a != b and D[a].get(b, 0) >= 4]
    train, test = r.sample(pool, 160), r.sample(pool, 160)
    short = [w for w in words if len(w) <= 4]
    cand = sorted({tuple(sorted((a, b))) for a in short for b in short if a != b and 2 <= D[a].get(b, 0) <= 5})
    print("candidates", len(cand), "mean distance", sum(D[a][b] for a, b in test) / len(test), flush=True)
    def mean_len(rules, tasks):
        by = collections.defaultdict(list)
        for a, b in tasks: by[a].append(b)
        tot = 0
        for a, bs in by.items():
            d = distances(a, rules, maxlen); tot += sum(d[b] for b in bs)
        return tot / len(tasks)
    chosen, rows = [], []
    def record(k, rules, name):
        ex = [expanded(a, b, rules, maxlen) for a, b in test]; br = [len(neighbours(w, rules, maxlen)) for w in words]
        dp = sorted(deepening(a, b, rules, maxlen, None) for a, b in test)
        rows.append({"k": k, "added": name, "steps": sum(e[0] for e in ex) / len(ex), "opened": sum(e[1] for e in ex) / len(ex), "branching": sum(br) / len(br), "median_blind_choices": dp[len(dp) // 2]})
        print(rows[-1], flush=True)
    record(0, R, None); cands = r.sample(cand, min(70, len(cand)))
    for k in range(1, 11):
        best = min((c for c in cands if c not in chosen), key=lambda c: mean_len(both_ways(base + chosen + [c]), train))
        chosen.append(best); record(k, both_ways(base + chosen), f"{best[0]} ↔ {best[1]}")
    rnd = []
    for s in range(6):
        pick = random.Random(100 + s).sample(cands, 3); rnd.append(mean_len(both_ways(base + pick), test))
    (HERE / "results/shortcuts.json").write_text(json.dumps({"base": base, "maxlen": maxlen, "tasks": len(test), "candidates": len(cands), "rows": rows, "three_random": rnd}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("three random", rnd)

if __name__ == "__main__": main()

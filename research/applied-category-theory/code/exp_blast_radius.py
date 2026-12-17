"""Section 20.  One false statement in a knowledge base: how far it travels, and what provenance saves."""
import itertools, json, pathlib, random
from collections import deque
HERE = pathlib.Path(__file__).resolve().parent

def base(seed, facts=60, derived=240, width=2, alt=0.35):
    """Horn rules: every derived statement has one or two ways to be concluded from earlier statements."""
    r, rules = random.Random(seed), []
    for i in range(facts, facts + derived):
        for _ in range(1 + (r.random() < alt)): rules.append((tuple(r.sample(range(max(0, i - 90), i), width)), i))
    return rules

def closure(known, rules):
    K = set(known); ch = True
    while ch:
        ch = False
        for body, h in rules:
            if h not in K and all(b in K for b in body): K.add(h); ch = True
    return K

def main(n=200):
    rows = []
    for s in range(n):
        R = base(s); B = range(60); bad = random.Random(s).randrange(60); full = closure(B, R)
        touched = set([bad]); ch = True
        while ch:
            ch = False
            for body, h in R:
                if h not in touched and any(b in touched for b in body): touched.add(h); ch = True
        keep = closure([b for b in B if b != bad], R); lost = full - keep
        rows.append({"derived": len(full) - 60, "touched": len(touched) - 1, "truly_lost": len(lost) - 1})
    f = lambda k: sorted(x[k] for x in rows)
    q = lambda v, p: v[int(p * (len(v) - 1))]
    s = {"trials": n, "facts": 60, "derived": 240, "touched": {p: q(f("touched"), p / 100) for p in (10, 50, 90)}, "truly_lost": {p: q(f("truly_lost"), p / 100) for p in (10, 50, 90)},
         "mean_touched": sum(f("touched")) / n, "mean_lost": sum(f("truly_lost")) / n, "max_touched": f("touched")[-1], "hist_touched": f("touched"), "hist_lost": f("truly_lost")}
    # string systems with a negation: A and B swapped
    neg = str.maketrans("AB", "BA"); sysrows = []
    words = ["".join(w) for k in (1, 2) for w in itertools.product("AB", repeat=k)]
    sides = words + ["".join(w) for w in itertools.product("AB", repeat=3)]
    cand = [(a, b) for a in words for b in sides if a != b and len(b) >= len(a)]
    r = random.Random(0); L = 8; half = 2 ** (L - 1)
    for _ in range(400):
        rules = r.sample(cand, 2); start = r.choice(["A", "AB", "AAB", "ABB"]); S = {start}; fr = deque([start])
        while fr:
            w = fr.popleft()
            for a, b in rules:
                i = w.find(a)
                while i >= 0:
                    v = w[:i] + b + w[i + len(a):]
                    if len(v) <= L and v not in S: S.add(v); fr.append(v)
                    i = w.find(a, i + 1)
        at = [w for w in S if len(w) == L]; both = any(w.translate(neg) in S for w in at)
        sysrows.append({"rules": rules, "start": start, "reached": len(at) / 2 ** L, "contradicts": both})
    s["strings"] = {"systems": len(sysrows), "length": L, "contradictory": sum(x["contradicts"] for x in sysrows), "consistent_complete": sum(not x["contradicts"] and x["reached"] == .5 for x in sysrows),
                    "consistent_incomplete": sum(not x["contradicts"] and x["reached"] < .5 for x in sysrows), "contradictory_over_half": sum(x["contradicts"] and x["reached"] > .5 for x in sysrows), "rows": sysrows}
    (HERE / "results/blast_radius.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: v for k, v in s.items() if not k.startswith("hist") and k != "strings"}); print({k: v for k, v in s["strings"].items() if k != "rows"})

if __name__ == "__main__": main()

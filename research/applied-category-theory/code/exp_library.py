"""Section 26.  Counts on the whole Metamath library: hubs, depth, axioms used, and the cost of unrolling.

    python exp_library.py path/to/set.mm
"""
import collections, json, math, pathlib, sys
from setmm import parse, HERE

FAMOUS = {"pythag": "Pythagorean theorem (triangle form)", "pythi": "Pythagorean theorem (inner product form)", "sbth": "Schröder–Bernstein theorem", "2logb9irr": "log₂ 9 is irrational",
 "sqrt2irr": "√2 is irrational", "infpn2": "Infinitely many primes", "fta": "Fundamental theorem of algebra", "dirith": "Dirichlet's theorem on primes", "ruc": "The reals are uncountable",
 "canth": "Cantor's theorem", "efeul": "Euler's formula", "ftc1": "Fundamental theorem of calculus, part 1", "bpos": "Bertrand's postulate", "wilth": "Wilson's theorem", "lagsubg": "Lagrange's theorem (groups)",
 "sylow1": "Sylow's first theorem", "binom": "Binomial theorem", "ramsey": "Ramsey's theorem", "divalg": "Division algorithm", "lgsquad": "Quadratic reciprocity", "2p2e4": "2 + 2 = 4", "pm2.43": "pm2.43 (a lemma of logic)",
 "heron": "Heron's formula", "konigsberg": "Königsberg bridges", "pntlem3": "pntlem3", "pnt": "Prime number theorem", "ballotth": "Ballot problem", "cayleyhamilton": "Cayley–Hamilton theorem", "bezout": "Bézout's identity", "1arith": "Unique factorization of integers"}

def main(path):
    names, kind, stmt, deps, com = parse(path)
    idx = {n: i for i, n in enumerate(names)}
    logical = {n for n in names if kind[n] in ("axiom", "definition", "theorem", "other")}
    D = {n: [d for d in deps[n] if d in logical] for n in names if n in logical}
    thms = [n for n in D if kind[n] == "theorem"]; axioms = [n for n in D if kind[n] == "axiom"]
    used = collections.Counter(d for n in thms for d in D[n])
    # closure sizes for the famous ones, and unrolled size (how many copies of statements if no lemma could be reused)
    log_unroll, depth = {}, {}
    for n in names:
        if n not in D: continue
        ds = [d for d in D[n]]
        if not ds: log_unroll[n] = 0.0; depth[n] = 0
        else:
            m = max(log_unroll[d] for d in ds); log_unroll[n] = m + math.log10(sum(10 ** (log_unroll[d] - m) for d in ds) + 10 ** (-m)); depth[n] = 1 + max(depth[d] for d in ds)
    def closure(n):
        seen, st = {n}, [n]
        while st:
            for d in D[st.pop()]:
                if d not in seen: seen.add(d); st.append(d)
        return seen
    fam = []
    for n, title in FAMOUS.items():
        if n not in D: continue
        c = closure(n)
        fam.append({"label": n, "title": title, "theorems": sum(kind[x] == "theorem" for x in c) - 1, "axioms": sum(kind[x] == "axiom" for x in c), "definitions": sum(kind[x] == "definition" for x in c),
                    "log10_unrolled": round(log_unroll[n], 1), "depth": depth[n]})
    fam.sort(key=lambda f: f["theorems"])
    top = [{"label": n, "uses": k, "statement": stmt[n][:90], "about": com[n][:140].replace("\n", " ")} for n, k in used.most_common(40) if kind[n] == "theorem"]
    uses = sorted((used.get(n, 0) for n in thms), reverse=True); tot = sum(uses)
    share = lambda k: sum(uses[:k]) / tot
    s = {"statements": len(names), "theorems": len(thms), "axioms": len(axioms), "citations": tot, "never_cited": sum(u == 0 for u in uses), "cited_once": sum(u == 1 for u in uses),
         "share_top_10": share(10), "share_top_100": share(100), "share_top_1pct": share(len(uses) // 100), "median_uses": uses[len(uses) // 2],
         "rank_curve": [[k, uses[k - 1]] for k in sorted({int(round(10 ** (i / 12))) for i in range(0, 56)}) if k <= len(uses) and uses[k - 1] > 0],
         "depth_hist": sorted(collections.Counter(min(400, 10 * (depth[n] // 10)) for n in thms).items()), "max_depth": max(depth[n] for n in thms), "top": top[:20], "famous": fam}
    (HERE / "results/library.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    return s

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    s = main(sys.argv[1]); print({k: v for k, v in s.items() if k not in ("top", "famous", "rank_curve", "depth_hist")})
    for t in s["top"][:12]: print(t["label"], t["uses"], t["statement"][:60])
    for f in s["famous"]: print(f)

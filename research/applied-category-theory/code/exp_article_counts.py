"""Two more of the article's counts, for the blog post.

1. The single Boolean axiom ((x.y).z).(x.((x.z).x)) = z has "no size-3 models, 12 size-4 models".
   Every 4 x 4 table is 4^16, about 4.3 billion, so this fills a table cell by cell and stops as soon
   as one instance of the axiom fails.
2. Which axioms of set.mm the Pythagorean theorem does not use.

    python exp_article_counts.py path/to/set.mm
"""
import collections, itertools, json, pathlib, sys
from setmm import parse, HERE

def models(n):
    T = [[None] * n for _ in range(n)]; inst = list(itertools.product(range(n), repeat=3)); found = []
    def value(x, y, z):
        """(left side, None), or (None, the first empty cell that is needed)"""
        def op(a, b):
            if T[a][b] is None: raise LookupError((a, b))
            return T[a][b]
        try: return op(op(op(x, y), z), op(x, op(op(x, z), x))), None
        except LookupError as e: return None, e.args[0]
    def go():
        need = collections.Counter()
        for x, y, z in inst:
            v, cell = value(x, y, z)
            if cell is not None: need[cell] += 1
            elif v != z: return
        if not need:
            assert all(c is not None for r in T for c in r); found.append([r[:] for r in T]); return
        (a, b), _ = need.most_common(1)[0]
        for c in range(n): T[a][b] = c; go()
        T[a][b] = None
    go(); return found

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); out = {}
    for n in (2, 3, 4):
        M = models(n); out[f"models_{n}"] = len(M); print(n, "elements:", len(M), "models", flush=True)
    names, kind, stmt, deps, com = parse(sys.argv[1]); seen, st = {"pythag"}, ["pythag"]
    while st:
        for d in deps[st.pop()]:
            if d not in seen and kind[d] != "syntax": seen.add(d); st.append(d)
    ax = [n for n in names if kind[n] == "axiom"]; main = ax[:ax.index("ax-mulf") + 1]
    users = collections.Counter(d for n in names for d in deps[n])
    out["theorems_behind_pythag"] = sum(kind[x] == "theorem" for x in seen) - 1; out["axioms_used"] = [a for a in ax if a in seen]; out["main_axioms_not_used"] = [a for a in main if a not in seen]
    print(out["theorems_behind_pythag"], len(out["axioms_used"]), "axioms used; main ones not used:", out["main_axioms_not_used"], "| used:", out["axioms_used"])
    for a in out["main_axioms_not_used"]: print("  ", a, users[a], com[a][:260].replace("\n", " "))
    (HERE / "results/article_counts.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

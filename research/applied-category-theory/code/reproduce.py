"""Checks of the article's own published counts.  Each line says what the article reports and what this code finds."""
import json, pathlib
from magma import all_tables, satisfied, laws
from rewriting import both_ways, shortest_paths, path_classes, distances, steps
HERE = pathlib.Path(__file__).resolve().parent

def statements(rule, n):
    """Accumulative string system: every two-way rule rewrites every other rule, n times over."""
    S = {tuple(sorted(rule))}
    for _ in range(n):
        new = set(S)
        for r in S:
            for s in S:
                for a, b in (r, r[::-1]):
                    for side in (0, 1):
                        for _, _, w in steps(s[side], [(a, b)]):
                            new.add(tuple(sorted((w, s[1 - side]))))
        S = new
    return S

if __name__ == "__main__":
    out = []
    ax = ((0, 1), ((1, 0), 1))                                   # x∘y = (y∘x)∘y, the article's running example
    for n, said in ((2, 6), (3, 221)):
        k = int(satisfied(ax, all_tables(n), n).sum()); out.append([f"{n}-element models of x∘y = (y∘x)∘y", said, k])
    codes = [int("".join(map(str, t)), 2) for t, ok in zip(all_tables(2), satisfied(ax, all_tables(2), 2)) if ok]; out.append(["their codes", "0, 1, 5, 7, 10, 15", ", ".join(map(str, codes))])
    boole = (((( (0, 1), 2)), (0, ((0, 2), 0))), 2)              # ((x∘y)∘z)∘(x∘((x∘z)∘x)) = z
    out.append(["2-element models of the single Boolean axiom (Nand and Nor)", 2, int(satisfied(boole, all_tables(2), 2).sum())])
    out.append(["3-element models of the single Boolean axiom", 0, int(satisfied(boole, all_tables(3), 3).sum())])
    R = both_ways([("A", "BBB"), ("BB", "A")])
    for L in (5, 6, 7, 8):
        p = shortest_paths("A", "ABA", R, L); out.append([f"proofs of A ↔ ABA, words up to length {L}", 20, f"{len(p)} of length {len(p[0]) - 1 if p else None}, {path_classes(p, R)[0] if p else 0} classes"])
    R2 = [("A", "AA"), ("A", "BAAB")]; hits = []
    for t, d in distances("A", R2, 10).items():
        if 2 <= d <= 5:
            p = shortest_paths("A", t, R2, 10)
            if len(p) == 15: hits.append((t, d, path_classes(p, R2)[0]))
    out.append(["targets of {A→AA, A→BAAB} with 15 proofs, (target, steps, classes)", "one, with two kinds", str(hits[:12])])
    for r in (("AB", "B"), ("AB", "BA")):
        S = statements(r, 1); neg = lambda w: w.translate(str.maketrans("AB", "BA")); bad = [s for s in S if tuple(sorted((neg(s[0]), neg(s[1])))) in S]
        out.append([f"{r[0]} ↔ {r[1]} with its negation after one step", "none" if r == ("AB", "B") else "yes", str(bad[:3])])
    L = laws(2); out.append(["laws with at most 2 operations (Equational Theories Project numbering)", 46, len(L)])
    for a, b, c in out: print(f"{a:75} said {b!s:20} found {c}")
    (HERE / "results/reproduce.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

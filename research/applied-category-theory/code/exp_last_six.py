"""The six implications that short proofs and models of size 3 leave open, settled by a search for larger models.

A table for x = y∘(x∘y) is a set of rotating triples: if a∘b = c, then b∘c = a and c∘a = b.
So the search fills the table three cells at a time.
"""
import itertools, json, pathlib
from magma import laws, leaves, show
HERE = pathlib.Path(__file__).resolve().parent

def value(t, T, env): return env[t] if isinstance(t, int) else T[value(t[0], T, env)][value(t[1], T, env)]
def holds(law, T):
    n, k = len(T), max(leaves(law[0]) + leaves(law[1])) + 1
    return all(value(law[0], T, e) == value(law[1], T, e) for e in itertools.product(range(n), repeat=k))

def rotating_tables(n):
    T = [[None] * n for _ in range(n)]
    def go():
        cell = next(((a, b) for a in range(n) for b in range(n) if T[a][b] is None), None)
        if cell is None: yield [row[:] for row in T]; return
        a, b = cell
        for c in range(n):
            put = []
            ok = True
            for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
                if T[x][y] is None: T[x][y] = z; put.append((x, y))
                elif T[x][y] != z: ok = False; break
            if ok: yield from go()
            for x, y in put: T[x][y] = None
    yield from go()

if __name__ == "__main__":
    L = laws(2); d = json.load(open(HERE / "results/bracketing.json", encoding="utf-8")); out = []
    for a, b in d["open"]:
        found = None
        for n in range(1, 8):
            found = next((T for T in rotating_tables(n) if not holds(L[b], T)), None)
            if found: break
        if found: assert holds(L[a], found) and not holds(L[b], found)
        out.append({"law": a, "question": b, "size": len(found) if found else None, "table": found})
        print(f"{show(L[a][0])} = {show(L[a][1])}  =>  {show(L[b][0])} = {show(L[b][1])} :", f"refuted by a table of size {n}" if found else "still open", found, flush=True)
    (HERE / "results/last_six.json").write_text(json.dumps(out), encoding="utf-8")

"""One binary operation: terms, laws, finite models, and proofs whose expressions are kept below a size limit."""
from __future__ import annotations
import functools, itertools
import numpy as np

# a term is an int (a variable) or a pair (left, right)

@functools.lru_cache(None)
def shapes(n):
    if n == 0: return ("*",)
    return tuple((l, r) for k in range(n) for l in shapes(k) for r in shapes(n - 1 - k))

def fill(shape, it):
    return next(it) if shape == "*" else (fill(shape[0], it), fill(shape[1], it))

def leaves(t): return [t] if isinstance(t, int) else leaves(t[0]) + leaves(t[1])
def ops(t): return 0 if isinstance(t, int) else 1 + ops(t[0]) + ops(t[1])
def rename(t, m): return m[t] if isinstance(t, int) else (rename(t[0], m), rename(t[1], m))

def canon(l, r):
    m = {}
    for v in leaves(l) + leaves(r): m.setdefault(v, len(m))
    return rename(l, m), rename(r, m)

def laws(max_ops):
    """Every law l = r with at most max_ops operations, up to renaming variables and swapping sides."""
    seen, out = set(), []
    for n in range(max_ops + 1):
        for k in range(n + 1):
            for a in shapes(k):
                for b in shapes(n - k):
                    m = n + 2
                    for vs in itertools.product(range(m), repeat=m):
                        top = -1; ok = True
                        for v in vs:
                            if v > top + 1: ok = False; break
                            top = max(top, v)
                        if not ok: continue
                        it = iter(vs); l, r = fill(a, it), fill(b, it)
                        if l == r and n > 0: continue
                        c = min(canon(l, r), canon(r, l), key=repr)
                        if c not in seen: seen.add(c); out.append((l, r) if canon(l, r) == c else (l, r))
    return out

def show(t, names="xyzwuv", top=True):
    if isinstance(t, int): return names[t]
    s = f"{show(t[0], names, False)}∘{show(t[1], names, False)}"
    return s if top else f"({s})"

def all_tables(n):
    """Every multiplication table on n elements, one per row."""
    k = n ** (n * n); e = np.arange(k); out = np.empty((k, n * n), np.int8)
    for j in range(n * n - 1, -1, -1): out[:, j] = e % n; e = e // n
    return out

def evaluate(t, T, n, env):
    if isinstance(t, int): return np.full(len(T), env[t], np.int64)
    a, b = evaluate(t[0], T, n, env), evaluate(t[1], T, n, env)
    return T[np.arange(len(T)), a * n + b].astype(np.int64)

def satisfied(law, T, n):
    """Which tables obey the law for every value of its variables."""
    l, r = law; k = max(leaves(l) + leaves(r)) + 1; ok = np.ones(len(T), bool)
    for env in itertools.product(range(n), repeat=k):
        i = np.flatnonzero(ok)
        if not len(i): break
        ok[i] &= evaluate(l, T[i], n, env) == evaluate(r, T[i], n, env)
    return ok

class Bounded:
    """Consequences of a law using only expressions with at most `size` operations in `k` fixed symbols."""
    def __init__(self, k, size):
        self.k, self.size, self.terms = k, size, []
        by = [[i for i in range(k)]]
        for n in range(1, size + 1): by.append([(a, b) for j in range(n) for a in by[j] for b in by[n - 1 - j]])
        self.terms = [t for lv in by for t in lv]; self.id = {t: i for i, t in enumerate(self.terms)}; self.by = by
        self.kids = [None if isinstance(t, int) else (self.id[t[0]], self.id[t[1]]) for t in self.terms]

    def close(self, law, rounds=50):
        l, r = law; nv = max(leaves(l) + leaves(r)) + 1; par = list(range(len(self.terms)))
        def find(i):
            while par[i] != i: par[i] = par[par[i]]; i = par[i]
            return i
        def count(t):
            c = [0] * nv
            for v in leaves(t): c[v] += 1
            return c
        cl, cr, ol, or_ = count(l), count(r), ops(l), ops(r)
        def subs(i, env, room_l, room_r):
            if i == nv: yield tuple(env); return
            for n in range(self.size + 1):
                if n * cl[i] > room_l or n * cr[i] > room_r: break
                for t in self.by[n]: yield from subs(i + 1, env + [t], room_l - n * cl[i], room_r - n * cr[i])
        def put(t, env): return env[t] if isinstance(t, int) else (put(t[0], env), put(t[1], env))
        for env in subs(0, [], self.size - ol, self.size - or_):
            a, b = find(self.id[put(l, env)]), find(self.id[put(r, env)])
            if a != b: par[a] = b
        for _ in range(rounds):
            sig, changed = {}, False
            for i, kd in enumerate(self.kids):
                if kd is None: continue
                s = (find(kd[0]), find(kd[1])); j = sig.get(s)
                if j is None: sig[s] = i
                else:
                    a, b = find(i), find(j)
                    if a != b: par[a] = b; changed = True
            if not changed: break
        return lambda t, u: find(self.id[t]) == find(self.id[u])

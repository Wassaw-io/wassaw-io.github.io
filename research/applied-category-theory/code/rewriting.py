"""String rewriting, multiway graphs, proof paths, and the shape of the space of proofs."""
from __future__ import annotations
import collections, itertools

def both_ways(rules):
    return [r for a, b in rules for r in ((a, b), (b, a))]

def steps(w, rules):
    """Every single rewrite of w, as (position, rule index, result)."""
    for k, (a, b) in enumerate(rules):
        i = w.find(a)
        while i >= 0:
            yield i, k, w[:i] + b + w[i + len(a):]
            i = w.find(a, i + 1)

def neighbours(w, rules, maxlen):
    return {v for _, _, v in steps(w, rules) if 0 < len(v) <= maxlen and v != w}

def distances(start, rules, maxlen, limit=10**9):
    d, q = {start: 0}, collections.deque([start])
    while q:
        w = q.popleft()
        if d[w] >= limit: continue
        for v in neighbours(w, rules, maxlen):
            if v not in d: d[v] = d[w] + 1; q.append(v)
    return d

def shortest_paths(s, t, rules, maxlen, extra=0):
    """Every path from s to t of length at most shortest + extra that gets closer to t or wastes no more than `extra`."""
    ds, dt = distances(s, rules, maxlen), distances(t, [(b, a) for a, b in rules], maxlen)
    if t not in ds: return []
    L, out = ds[t] + extra, []
    def go(path):
        w = path[-1]
        if w == t: out.append(tuple(path)); return
        for v in sorted(neighbours(w, rules, maxlen)):
            if v in dt and len(path) + dt[v] <= L and v not in path: go(path + [v])
    go([s]); return out

def independent(w, rules):
    """Pairs of rewrites of w that touch separate parts of the word.  Doing them in either order gives the same word."""
    S = list(steps(w, rules))
    for (i, k, _), (j, l, _) in itertools.combinations(S, 2):
        a, b, c, d = rules[k][0], rules[k][1], rules[l][0], rules[l][1]
        if i + len(a) <= j: lo, hi = (i, a, b), (j, c, d)
        elif j + len(c) <= i: lo, hi = (j, c, d), (i, a, b)
        else: continue
        (p, x, y), (q, u, v) = lo, hi
        one = w[:p] + y + w[p + len(x):]; two = w[:q] + v + w[q + len(u):]
        both = w[:p] + y + w[p + len(x):q] + v + w[q + len(u):]
        yield one, two, both

def path_classes(paths, rules):
    """Group paths that differ only by swapping neighbouring independent rewrites."""
    idx = {p: i for i, p in enumerate(paths)}; par = list(range(len(paths)))
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    squares = {}
    for p in paths:
        for w in p:
            if w not in squares:
                squares[w] = collections.defaultdict(set)
                for one, two, both in independent(w, rules):
                    squares[w][(one, both)].add(two); squares[w][(two, both)].add(one)
    for p in paths:
        for i in range(1, len(p) - 1):
            for alt in squares[p[i - 1]].get((p[i], p[i + 1]), ()):
                q = p[:i] + (alt,) + p[i + 1:]
                if q in idx: par[find(idx[q])] = find(idx[p])
    return len({find(i) for i in range(len(paths))}), [find(i) for i in range(len(paths))]

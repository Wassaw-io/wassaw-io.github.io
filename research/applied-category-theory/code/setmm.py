"""Section 26.  The dependency graph of a real library of mathematics.

Reads the Metamath database set.mm (public domain, https://github.com/metamath/set.mm) and
recovers which theorem's proof cites which, for every theorem in it.

    python setmm.py path/to/set.mm
"""
from __future__ import annotations
import collections, json, math, pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent

def parse(path):
    """Statement order is kept, so every theorem's dependencies come earlier in the list."""
    txt = pathlib.Path(path).read_text(encoding="ascii", errors="replace")
    tok = re.compile(r"\$\(.*?\$\)|\S+", re.S)
    names, kind, stmt, deps, comment = [], {}, {}, {}, {}
    label = last_comment = None; it = tok.finditer(txt); cur = []
    hyps = set()
    for m in it:
        t = m.group(0)
        if t.startswith("$("): last_comment = t[2:-2].strip(); continue
        if t in ("${", "$}"): cur = []; continue
        if t in ("$c", "$v", "$d", "$f", "$e", "$a", "$p"):
            body = []
            while True:
                u = next(it).group(0)
                if u.startswith("$(") : continue
                if u in ("$.", "$="): break
                body.append(u)
            if t in ("$f", "$e"): hyps.add(label)
            if t in ("$a", "$p"):
                names.append(label); stmt[label] = " ".join(body); comment[label] = last_comment or ""
                kind[label] = ("axiom" if label.startswith("ax-") else "definition" if label.startswith("df-") else "syntax" if body and body[0] != "|-" else "other") if t == "$a" else ("theorem" if body and body[0] == "|-" else "syntax")
                d = []
                if t == "$p":
                    pf = []
                    while True:
                        u = next(it).group(0)
                        if u.startswith("$("): continue
                        if u == "$.": break
                        pf.append(u)
                    if pf and pf[0] == "(": d = pf[1:pf.index(")")]
                    else: d = [x for x in pf if x not in hyps]
                deps[label] = [x for x in dict.fromkeys(d) if x not in hyps]
            label = None; continue
        label = t
    return names, kind, stmt, deps, comment

"""Does the exact check of work/semantic-cache help on real customer questions?

Same replay as experiment.py (Banking77, three random orders, one fixed threshold).  A stored answer is reused only if
compatible() from the semantic-cache experiment also accepts the pair, looking at the ten most similar stored questions.

    python check.py --emb b77_emb.npy --meta b77_meta.npy --rules ../experiment.py
"""
import argparse, collections, importlib.util, json, pathlib, sys
import numpy as np
sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); [ap.add_argument("--" + k, required=True) for k in ("emb", "meta", "rules")]; a = ap.parse_args()
spec = importlib.util.spec_from_file_location("rules", a.rules); rules = importlib.util.module_from_spec(spec); spec.loader.exec_module(rules)
E = np.load(a.emb); M = np.load(a.meta); text, intent = M[:, 1], M[:, 2]; N = len(E); SIG = [rules.signature(str(t)) for t in text]

def replay(order, t, check):
    S = np.zeros_like(E); idx = np.zeros(N, int); m = hit = wrong = 0; why = collections.Counter()
    for i in order:
        if m:
            s = S[:m] @ E[i]; js = np.argsort(-s)[:10] if check else [int(s.argmax())]
            for j in js:
                if s[j] < t: j = -1; break
                r = rules.compatible(SIG[idx[j]], SIG[i]) if check else None
                if r is None: break
                why[(r, bool(intent[idx[j]] == intent[i]))] += 1; j = -1
            if j >= 0: hit += 1; wrong += intent[idx[j]] != intent[i]; continue
        S[m] = E[i]; idx[m] = i; m += 1
    return hit / N, wrong / hit, m, why

out = {}
for t in (0.80, 0.85, 0.90, 0.95):
    for c in (False, True):
        rs = [replay(np.random.default_rng(s).permutation(N), t, c) for s in range(3)]; w = sum((r[3] for r in rs), collections.Counter())
        out[f"{t:.2f}{' checked' if c else ''}"] = dict(hit=round(float(np.mean([r[0] for r in rs])), 4), wrong_of_hits=round(float(np.mean([r[1] for r in rs])), 4), stored=round(float(np.mean([r[2] for r in rs]))), refused_right=sum(v for k, v in w.items() if k[1]), refused_wrong=sum(v for k, v in w.items() if not k[1]))
        print(t, c, out[f"{t:.2f}{' checked' if c else ''}"], dict(w), flush=True)
(HERE / "check.json").write_text(json.dumps(out, indent=1))

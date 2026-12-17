"""When is an old answer good enough for a new question?

A semantic cache returns a stored answer if the new question is similar enough to an old one.
Here the questions come from 12 kinds of customer request with known details (order numbers,
cities, plans), so it is known for every pair whether the same answer is right.

Three policies:
    similarity          serve the most similar stored question above a threshold
    similarity + check  the same, but numbers, names, directions and opposite words must match
    exact               serve only identical text

The check is then tried on PAWS (Zhang et al. 2019, Google), where word order decides the meaning.

    python experiment.py path/to/paws_test.csv
"""
import csv, itertools, json, pathlib, random, re, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CITY = ["Tampa", "Orlando", "Miami", "Atlanta", "Austin", "Denver"]
PLAN = ["Basic", "Plus", "Pro"]
DAY = ["Monday", "Wednesday", "Friday", "Saturday", "Sunday"]
NUM = ["10482", "10428", "20917", "20971", "33105", "58260"]

# each kind: (slots, four wordings)
KINDS = {
    "refund status": ({"n": NUM}, ["Where is my refund for order {n}?", "Has the refund for order {n} been sent yet?", "I am still waiting for the money back on order {n}.", "What is the status of the refund on order {n}?"]),
    "shipping price": ({"a": CITY, "b": CITY}, ["How much is shipping from {a} to {b}?", "What does it cost to ship a parcel from {a} to {b}?", "What would I pay to send a box to {b} from {a}?", "Price for a delivery from {a} to {b}, please."]),
    "cancel": ({"w": ["before", "after"]}, ["Can I cancel an order {w} it ships?", "Is it possible to cancel {w} the order has shipped?", "I want to cancel my order {w} shipping.  Is that allowed?", "What happens if I cancel {w} the order ships?"]),
    "opened item": ({"w": ["opened", "unopened"]}, ["Can I return an {w} item?", "Do you take back {w} products?", "Is an {w} box still returnable?", "What is the return policy for {w} items?"]),
    "receipt": ({"w": ["with", "without"]}, ["Can I return something {w} a receipt?", "Do you accept returns {w} a receipt?", "I have an item {w} a receipt.  Can I bring it back?", "Is a refund possible {w} the receipt?"]),
    "delivery day": ({"d": DAY, "c": CITY}, ["Do you deliver on {d} in {c}?", "Is {d} delivery available in {c}?", "Can my order arrive on a {d} in {c}?", "In {c}, do you bring packages on {d}?"]),
    "plan price": ({"p": PLAN, "w": ["month", "year"]}, ["How much is the {p} plan per {w}?", "What does the {p} plan cost each {w}?", "What is the price of {p} for one {w}?", "I would like to know what a {w} of {p} costs."]),
    "plan change": ({"a": PLAN, "b": PLAN}, ["How do I switch from {a} to {b}?", "I want to move from the {a} plan to the {b} plan.", "Can I change my subscription to {b} from {a}?", "What is the process for going from {a} to {b}?"]),
    "opening hours": ({"d": DAY, "c": CITY}, ["When do you open on {d} in {c}?", "What are the opening hours in {c} on {d}?", "How early does the {c} store open on {d}?", "On {d}, what time does the {c} shop open?"]),
    "seats": ({"k": ["5", "10", "25", "50"]}, ["Is there a discount for {k} seats?", "What do {k} users cost?", "We are a team of {k}.  What would we pay?", "How much would {k} licenses be?"]),
    "address": ({"n": NUM}, ["Can I change the address on order {n}?", "I typed the wrong address for order {n}.", "Order {n} should go to a different address.", "How do I update the delivery address of order {n}?"]),
    "late parcel": ({"n": NUM}, ["Order {n} is late.  Where is it?", "My package from order {n} has not arrived.", "When will order {n} get here?", "Order {n} was due yesterday and did not come."]),
}

def questions():
    out = []
    for kind, (slots, words) in KINDS.items():
        for vals in itertools.product(*slots.values()):
            d = dict(zip(slots, vals))
            if d.get("a") is not None and d.get("a") == d.get("b"): continue
            for w, t in enumerate(words):
                out.append({"kind": kind, "slots": tuple(vals), "wording": w, "text": t.format(**d)})
    return out

OPPOSITE = [("before", "after"), ("opened", "unopened"), ("with", "without"), ("month", "year"), ("monthly", "yearly"), ("more", "less"), ("up", "down"),
            ("in", "out"), ("buy", "sell"), ("open", "closed"), ("increase", "decrease"), ("first", "last"), ("all", "none"), ("can", "cannot")]
FLIP = {a: (i, 0) for i, (a, b) in enumerate(OPPOSITE)} | {b: (i, 1) for i, (a, b) in enumerate(OPPOSITE)}

def signature(t):
    """What has to match before an answer may be reused.  Uses no knowledge of the question kinds."""
    words, names, first = [], set(), set()
    for part in re.split(r"[.?!]\s+", t):
        w = re.findall(r"[A-Za-z]+|\d+(?:\.\d+)?", part); words += w
        first |= {x for x in w[:1] if x[0].isupper()}          # a capital here may only mark the start of a sentence
        names |= {x for x in w[1:] if x[0].isupper() and x != "I"}
    role = {}
    for prep in ("from", "to"):
        m = re.search(rf"\b{prep}\s+(?:the\s+)?([A-Z][a-z]+)", t)
        if m: role[prep] = m.group(1)
    return {"numbers": {w for w in words if w[0].isdigit()}, "names": names, "first": first, "role": role,
            "opposites": {FLIP[w.lower()] for w in words if w.lower() in FLIP}, "negated": bool(re.search(r"\b(not|never|no)\b|n't\b", t.lower()))}

def compatible(s, q):
    if s["numbers"] != q["numbers"]: return "a different number"
    a, b = s["names"] | (s["first"] & q["names"]), q["names"] | (q["first"] & s["names"])
    if a != b: return "a different name"
    if any(s["role"].get(k) and q["role"].get(k) and s["role"][k] != q["role"][k] for k in ("from", "to")): return "the direction is reversed"
    for i, side in s["opposites"]:
        if (i, 1 - side) in q["opposites"] and (i, side) not in q["opposites"]: return "opposite words"
    return None

def main(paws=None):
    from sentence_transformers import SentenceTransformer
    import torch; torch.set_num_threads(3)
    enc = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    Q = questions(); r = random.Random(4)
    keys = sorted({(q["kind"], q["slots"]) for q in Q}); r.shuffle(keys)
    stored_keys = set(keys[: len(keys) // 2])
    stored = [r.choice([q for q in Q if (q["kind"], q["slots"]) == k]) for k in sorted(stored_keys)]
    used = {q["text"] for q in stored}
    new = [q for q in Q if q["text"] not in used]
    answerable = [q for q in new if (q["kind"], q["slots"]) in stored_keys]; other = [q for q in new if (q["kind"], q["slots"]) not in stored_keys]
    m = min(len(answerable), len(other), 250)
    new = r.sample(answerable, m) + r.sample(other, m)
    E = enc.encode([q["text"] for q in stored + new], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    S, N = E[: len(stored)], E[len(stored):]; sim = N @ S.T
    sig_s, sig_n = [signature(q["text"]) for q in stored], [signature(q["text"]) for q in new]
    rows = []
    for i, q in enumerate(new):
        order = np.argsort(-sim[i])[:10]; k = int(order[0])
        same = lambda j: (stored[j]["kind"], stored[j]["slots"]) == (q["kind"], q["slots"])
        ok = [int(j) for j in order if compatible(sig_s[j], sig_n[i]) is None]
        j = ok[0] if ok else None
        rows.append({"text": q["text"], "in_cache": i < m, "best": stored[k]["text"], "sim": round(float(sim[i, k]), 4), "right": same(k), "reason": compatible(sig_s[k], sig_n[i]),
                     "best_checked": None if j is None else stored[j]["text"], "sim_checked": None if j is None else round(float(sim[i, j]), 4), "right_checked": j is not None and same(j)})
    T = [round(.5 + .01 * i, 2) for i in range(50)]
    def curve(sk, rk):
        out = []
        for t in T:
            served = [x for x in rows if x[sk] is not None and x[sk] >= t]
            out.append([t, len(served), sum(x[rk] for x in served)])
        return out
    res = {"kinds": len(KINDS), "stored": len(stored), "new": len(new), "answerable": m,
           "similarity": curve("sim", "right"), "checked": curve("sim_checked", "right_checked"), "rows": rows}
    if paws:
        P = list(csv.DictReader(open(paws, encoding="utf-8")))
        a = [p["sentence1"] for p in P]; b = [p["sentence2"] for p in P]; y = np.array([int(p["label"]) for p in P])
        uniq = sorted(set(a) | set(b)); ix = {t: i for i, t in enumerate(uniq)}
        E = enc.encode(uniq, normalize_embeddings=True, batch_size=128, show_progress_bar=False)
        s = np.array([float(E[ix[u]] @ E[ix[v]]) for u, v in zip(a, b)])
        rank = np.argsort(np.argsort(s)); auc = (rank[y == 1].mean() - (y.sum() - 1) / 2) / (y == 0).sum()
        def order(t): return [w for w in re.findall(r"[A-Za-z0-9]+", t) if w[0].isupper() or w[0].isdigit()]
        same = np.array([order(u) == order(v) for u, v in zip(a, b)])
        hi = s >= .9
        res["paws"] = {"pairs": len(P), "paraphrases": int(y.sum()), "auc": round(float(auc), 4), "above_0.9": int(hi.sum()), "above_0.9_same_meaning": int((hi & (y == 1)).sum()),
                       "same_order": int(same.sum()), "same_order_same_meaning": int((same & (y == 1)).sum()), "hist": [[int(((s >= lo) & (s < lo + .02) & (y == v)).sum()) for lo in np.arange(.7, 1.0, .02)] for v in (0, 1)]}
    elif (HERE / "results.json").exists():
        old = json.loads((HERE / "results.json").read_text())
        if "paws" in old: res["paws"] = old["paws"]      # keep the saved benchmark when only the cache part is run again
    (HERE / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"})[:3000])

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

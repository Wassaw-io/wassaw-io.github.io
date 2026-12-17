"""Section 14.  Does the order of the facts change the answer?  The same four facts in eight orders, one question.

Every fact appears in every position twice.  If order did not matter, all eight runs would name the same supplier.
"""
import json, pathlib, random
from collections import Counter
from local_llm import LLM

HERE = pathlib.Path(__file__).resolve().parent
NAMES = ["Alder", "Birch", "Cedar", "Maple"]
ORDERS = [tuple(p[(i + k) % 4] for i in range(4)) for p in ((0, 1, 2, 3), (3, 2, 1, 0)) for k in range(4)]

def run(llm, n=20, seed=11):
    r, sets = random.Random(seed), []
    for _ in range(n):
        base = r.randint(40, 400)
        prices = [base + d for d in r.sample(range(0, 60), 4)]
        sets.append(dict(zip(NAMES, prices)))
    ask, idx = [], []
    for i, s in enumerate(sets):
        for o in ORDERS:
            perm = tuple(NAMES[k] for k in o)
            facts = "  ".join(f"{k} charges ${s[k]} per pallet." for k in perm)
            ask.append(f"{facts}  Which supplier is cheapest?  Answer with the name only."); idx.append((i, perm))
    ans = llm.choose(ask, NAMES)
    got = [[] for _ in sets]; pos = Counter(); posn = Counter()
    for (i, perm), (o, p) in zip(idx, ans):
        got[i].append(o); best = min(sets[i], key=sets[i].get)
        pos[perm.index(best)] += o == best; posn[perm.index(best)] += 1
    rows = []
    for s, g in zip(sets, got):
        best = min(s, key=s.get); c = Counter(g)
        rows.append({"prices": s, "best": best, "answers": dict(c), "distinct": len(c), "right": c[best], "majority_right": c.most_common(1)[0][0] == best})
    s = {"sets": n, "orders": len(ORDERS), "accuracy_single_order": sum(x["right"] for x in rows) / (len(ORDERS) * n),
         "same_answer_all_orders": sum(x["distinct"] == 1 for x in rows), "majority_accuracy": sum(x["majority_right"] for x in rows) / n,
         "accuracy_by_position_of_answer": [pos[k] / posn[k] for k in range(4)], "rows": rows}
    (HERE / "results/fact_order.json").write_text(json.dumps(s, indent=1))
    print("fact_order", {k: v for k, v in s.items() if k != "rows"}, flush=True)

if __name__ == "__main__":
    run(LLM())

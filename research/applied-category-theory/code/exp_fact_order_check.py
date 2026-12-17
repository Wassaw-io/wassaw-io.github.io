"""A second look at exp_fact_order.py, which scored only the first token of each answer.

Here the model writes its answer out, for the same 160 prompts and again with one price per line.
The supplier it names first counts as the answer.
"""
import json, pathlib, random, re, sys
from collections import Counter
from local_llm import LLM
from exp_fact_order import NAMES, ORDERS

HERE = pathlib.Path(__file__).resolve().parent

def sets(n=20, seed=11):
    r, out = random.Random(seed), []
    for _ in range(n):
        base = r.randint(40, 400)
        out.append(dict(zip(NAMES, [base + d for d in r.sample(range(0, 60), 4)])))
    return out

def named(text):
    hits = [(text.find(k), k) for k in NAMES if k in text]
    return min(hits)[1] if hits else None

def run(llm):
    S, res = sets(), {}
    for form, sep in (("one line", "  "), ("one price per line", "\n")):
        ask, idx = [], []
        for i, s in enumerate(S):
            for o in ORDERS:
                perm = [NAMES[k] for k in o]
                ask.append(sep.join(f"{k} charges ${s[k]} per pallet." for k in perm) + f"{sep}Which supplier is cheapest?  Answer with the name only."); idx.append((i, perm))
        ans = llm.generate(ask, max_new_tokens=10, batch=16)
        rows = [{"set": i, "order": p, "text": a, "answer": named(a), "best": min(S[i], key=S[i].get)} for (i, p), a in zip(idx, ans)]
        pos = [[q["answer"] == q["best"] for q in rows if q["order"].index(q["best"]) == k] for k in range(4)]
        by = [[q["answer"] for q in rows if q["set"] == i] for i in range(len(S))]
        res[form] = {"accuracy": sum(q["answer"] == q["best"] for q in rows) / len(rows), "no_name": sum(q["answer"] is None for q in rows),
                     "by_position_of_answer": [sum(p) / len(p) for p in pos], "position_named": dict(Counter(q["order"].index(q["answer"]) for q in rows if q["answer"])),
                     "same_answer_all_orders": sum(len(set(b)) == 1 for b in by), "majority_right": sum(Counter(b).most_common(1)[0][0] == min(S[i], key=S[i].get) for i, b in enumerate(by)), "rows": rows}
        print(form, {k: v for k, v in res[form].items() if k != "rows"}, flush=True)
        (HERE / "results/fact_order_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); run(LLM())

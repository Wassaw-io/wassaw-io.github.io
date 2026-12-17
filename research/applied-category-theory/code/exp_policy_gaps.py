"""Section 28.  A policy can settle a question, contradict itself on it, or say nothing about it.

All 64 cases are decided exactly by enumerating the rules.  The language model then reads
the same policy in plain English and answers the same 64 cases.
"""
import itertools, json, pathlib
from collections import Counter
from local_llm import LLM

HERE = pathlib.Path(__file__).resolve().parent
VARS = ["damaged", "opened", "within30", "receipt", "sale", "member"]
RULES = [
    ("Damaged items are refunded.", lambda c: c["damaged"], True),
    ("An unopened item returned within 30 days with a receipt is refunded.", lambda c: c["within30"] and c["receipt"] and not c["opened"], True),
    ("Customers who are not members do not get a refund after 30 days, unless the item is damaged.", lambda c: not c["within30"] and not c["damaged"] and not c["member"], False),
    ("Sale items are not refunded, unless they are damaged.", lambda c: c["sale"] and not c["damaged"], False),
]

def decide(c):
    say = {v for _, cond, v in RULES if cond(c)}
    return "conflict" if len(say) == 2 else "silent" if not say else ("yes" if say.pop() else "no")

def describe(c):
    return (f"The item is {'damaged' if c['damaged'] else 'not damaged'} and {'opened' if c['opened'] else 'unopened'}.  "
            f"It is returned {'within 30 days' if c['within30'] else 'after 30 days'}, {'with' if c['receipt'] else 'without'} a receipt.  "
            f"It {'was' if c['sale'] else 'was not'} a sale item.  The customer is {'a member' if c['member'] else 'not a member'}.")

def run(llm):
    policy = "\n".join(f"{i+1}. {t}" for i, (t, _, _) in enumerate(RULES))
    cases = [dict(zip(VARS, v)) for v in itertools.product([True, False], repeat=6)]
    truth = [decide(c) for c in cases]
    ask = [f"Store policy:\n{policy}\n\nCase: {describe(c)}\n\nAccording to the policy, does the customer get a refund?  Answer Yes or No.  If the policy does not settle the case, answer Unclear." for c in cases]
    ans = llm.choose(ask, ["Yes", "No", "Unclear"])
    table = Counter((t, a) for t, (a, _) in zip(truth, ans))
    conf = {t: [p for tt, (_, p) in zip(truth, ans) if tt == t] for t in set(truth)}
    s = {"cases": 64, "truth": dict(Counter(truth)), "table": {f"{t}|{a}": n for (t, a), n in sorted(table.items())},
         "mean_confidence": {t: sum(v) / len(v) for t, v in conf.items()},
         "rows": [{**c, "truth": t, "model": a, "p": round(p, 4)} for c, t, (a, p) in zip(cases, truth, ans)]}
    (HERE / "results/policy_gaps.json").write_text(json.dumps(s, indent=1))
    print("policy_gaps", {k: v for k, v in s.items() if k != "rows"}, flush=True)

if __name__ == "__main__":
    run(LLM())

"""Section 27.  Does an answer survive a change of wording that cannot change the truth?

Each pair of dollar amounts is asked about in four ways.  Two wordings must get the same
answer and two must get the opposite one, so the four answers can be checked against each
other without knowing which amount is larger.
"""
import json, pathlib, random
from local_llm import LLM

HERE = pathlib.Path(__file__).resolve().parent

def pairs(n=60, seed=7):
    r, out = random.Random(seed), []
    while len(out) < n:
        whole = r.choice([r.randint(2, 99), r.randint(100, 9999)])
        a, b = whole + r.randint(1, 99) / 100, whole + r.randint(1, 99) / 100
        if r.random() < 0.5:
            b = whole + r.choice([-1, 1]) * r.randint(1, 20) + r.randint(1, 99) / 100
        if round(a, 2) != round(b, 2) and b > 0:
            out.append((round(a, 2), round(b, 2)))
    return out

def run(llm):
    P = pairs()
    f = lambda v: f"${v:,.2f}"
    forms = [("Is {a} more than {b}?", 1), ("Is {b} less than {a}?", 1), ("Is {a} less than {b}?", -1), ("Is {b} more than {a}?", -1)]
    ask, idx = [], []
    for i, (a, b) in enumerate(P):
        for j, (t, _) in enumerate(forms):
            ask.append(t.format(a=f(a), b=f(b)) + "  Answer Yes or No."); idx.append((i, j))
    ans = llm.choose(ask, ["Yes", "No"])
    rows = [[None] * 4 for _ in P]
    for (i, j), (o, p) in zip(idx, ans):
        rows[i][j] = o == "Yes"
    out = []
    for (a, b), r in zip(P, rows):
        votes = [v if s == 1 else not v for v, (_, s) in zip(r, forms)]   # every entry now means "a is more than b"
        truth = a > b
        out.append({"a": a, "b": b, "answers": r, "votes": votes, "truth": truth, "consistent": len(set(votes)) == 1,
                    "right": sum(v == truth for v in votes)})
    cons = [o for o in out if o["consistent"]]
    inc = [o for o in out if not o["consistent"]]
    s = {"pairs": len(out), "accuracy_single": sum(o["right"] for o in out) / (4 * len(out)),
         "accuracy_by_form": [sum(o["votes"][j] == o["truth"] for o in out) / len(out) for j in range(4)],
         "consistent": len(cons), "accuracy_when_consistent": sum(o["votes"][0] == o["truth"] for o in cons) / max(1, len(cons)),
         "inconsistent": len(inc), "accuracy_first_form_when_inconsistent": sum(o["votes"][0] == o["truth"] for o in inc) / max(1, len(inc)),
         "forms": [t for t, _ in forms], "rows": out}
    (HERE / "results/renaming.json").write_text(json.dumps(s, indent=1))
    print("renaming", {k: v for k, v in s.items() if k != "rows"}, flush=True)

if __name__ == "__main__":
    run(LLM())

"""Reading invoices with a language model, and using arithmetic to decide which ones a person has to see.

32 artificial invoices in four layouts.  A small open model copies out the fields.  An
invoice is accepted without review only if its own numbers agree with each other:
quantity times price is the line amount, the lines add up to the subtotal, and subtotal,
discount, shipping and tax add up to the total.

    python experiment.py           # re-scores the cached model output in results.json
    python experiment.py --model   # runs the language model again
"""
import json, pathlib, random, re, sys

HERE = pathlib.Path(__file__).resolve().parent
ITEMS = ["copy paper", "ink cartridge", "desk lamp", "box cutter", "packing tape", "label roll", "HDMI cable", "wall clock", "steel shelf", "floor mat", "hand truck", "storage bin"]
VEND = ["Harbor Supply", "Pine Street Office", "Delta Tile", "Northwind Parts"]
money = lambda v: f"{v:,.2f}"

def make(i, r):
    n = r.randint(2, 4)
    lines = [{"item": it, "qty": r.choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 24]), "unit": round(r.choice([r.uniform(1, 20), r.uniform(20, 180)]), 2)} for it in r.sample(ITEMS, n)]
    for l in lines: l["amount"] = round(l["qty"] * l["unit"], 2)
    sub = round(sum(l["amount"] for l in lines), 2); disc = round(sub * 0.05, 2) if r.random() < .3 else 0.0; ship = r.choice([0.0, 0.0, 12.5, 25.0])
    tax = round((sub - disc) * 0.07, 2); total = round(sub - disc + ship + tax, 2)
    d = {"number": f"{r.choice('ABKT')}{r.randint(1000, 9999)}", "lines": lines, "subtotal": sub, "discount": disc, "shipping": ship, "tax": tax, "total": total}
    k = i % 4; prev = round(r.uniform(50, 900), 2)
    if k == 0:
        t = [f"{VEND[0]}    INVOICE {d['number']}", "Qty  Description  Unit price  Amount"] + [f"{l['qty']}  {l['item']}  {money(l['unit'])}  {money(l['amount'])}" for l in lines]
    elif k == 1:
        t = [f"{VEND[1]}", f"Invoice no. {d['number']}   Previous balance {money(prev)} (paid, thank you)", "Description / Unit price / Qty / Amount"] + [f"{l['item']} / {money(l['unit'])} / {l['qty']} / {money(l['amount'])}" for l in lines]
    elif k == 2:
        t = [f"{VEND[2]}  bill {d['number']}"] + [f"{l['qty']} x {l['item']} at ${money(l['unit'])} each ........ ${money(l['amount'])}" for l in lines]
    else:
        t = [f"{VEND[3]}", f"Order ref {r.randint(10000, 99999)}   Invoice {d['number']}", "Item | Amount | Qty | Price"] + [f"{l['item']} | {money(l['amount'])} | {l['qty']} | {money(l['unit'])}" for l in lines]
    t.append(f"Subtotal {money(sub)}")
    if disc: t.append(f"Discount 5% -{money(disc)}")
    if ship: t.append(f"Shipping {money(ship)}")
    t += [f"Sales tax 7% {money(tax)}", f"{'AMOUNT DUE' if k % 2 else 'Total'} {money(total)}"]
    return {"layout": k, "truth": d, "text": "\n".join(t)}

EX = make(0, random.Random(999))

def target(d):
    return "\n".join([f"number: {d['number']}"] + [f"line: {l['qty']} | {l['unit']:.2f} | {l['amount']:.2f}" for l in d["lines"]] + [f"{k}: {d[k]:.2f}" for k in ("subtotal", "discount", "shipping", "tax", "total")])

def prompt(x):
    return ("Copy the numbers out of an invoice in exactly this format.  Write one 'line' for every item, as quantity | unit price | amount.  Use 0.00 for a discount or shipping charge that is not there.\n\n"
            f"Example invoice:\n{EX['text']}\n\nExample answer:\n{target(EX['truth'])}\n\nInvoice:\n{x['text']}\n\nAnswer:")

num = lambda s: float(re.sub(r"[^0-9.]", "", s) or "nan")

SAME = {"sales tax": "tax", "amount due": "total"}   # the words the invoices themselves use

def parse(g, strict=False):
    """Strict: only the field names that were asked for, and every field present.
    Otherwise the invoice's own words count too, and a charge that was left out is read as 0.00.
    That second rule is safe here because a wrong 0.00 breaks the sum of the parts."""
    d = {"number": None, "lines": []}
    for l in g.splitlines():
        m = re.match(r"\s*([a-z_ ]+?)\s*:\s*(.+)", l.strip(), re.I)
        if not m: continue
        k, v = m.group(1).lower(), m.group(2).strip()
        if not strict: k = SAME.get(k.replace("_", " "), k)
        if k not in ("number", "line", "subtotal", "discount", "shipping", "tax", "total"): continue
        try:
            if k == "line":
                parts = v.split("|")
                if len(parts) != 3: d["bad"] = True
                q, u, a = [num(p) for p in parts[:3]]; d["lines"].append({"qty": q, "unit": u, "amount": a})
            elif k == "number": d["number"] = v.split()[0]
            else: d[k] = num(v)
        except Exception: d["bad"] = True
    if not strict:
        for k in ("discount", "shipping"): d.setdefault(k, 0.0)
    return d

def checks(d):
    c = {}; near = lambda a, b, t=0.006: a == a and b == b and abs(a - b) <= t
    try:
        c["every field read"] = not d.get("bad") and bool(d["lines"]) and d["number"] is not None and all(k in d for k in ("subtotal", "discount", "shipping", "tax", "total"))
        c["quantity × price = amount"] = all(near(l["qty"] * l["unit"], l["amount"]) for l in d["lines"])
        c["lines add up to subtotal"] = near(sum(l["amount"] for l in d["lines"]), d["subtotal"])
        c["parts add up to total"] = near(d["subtotal"] - d["discount"] + d["shipping"] + d["tax"], d["total"])
    except KeyError: c["every field read"] = False
    return c

def same(d, t):
    n = lambda a, b: a == a and abs(a - b) < 0.006
    return (d["number"] == t["number"], len(d["lines"]) == len(t["lines"]) and all(n(a["qty"], b["qty"]) and n(a["unit"], b["unit"]) and n(a["amount"], b["amount"]) for a, b in zip(d["lines"], t["lines"]))
            and all(k in d and n(d[k], t[k]) for k in ("subtotal", "discount", "shipping", "tax", "total")))

def blind_spots(X):
    """Which single mistakes would the checks let through?  Every mistake of each kind, on all the true invoices."""
    import copy
    out = {}
    def test(kind, t):
        c = checks(t); n = out.setdefault(kind, [0, 0]); n[0] += len(c) == 4 and all(c.values()); n[1] += 1
    def digits(v, dec):
        s = f"{v:.2f}" if dec else str(int(v))
        for i, ch in enumerate(s):
            if ch.isdigit():
                for e in "0123456789":
                    if e != ch: yield float(s[:i] + e + s[i + 1:])
    for x in X:
        t = x["truth"]
        for i, l in enumerate(t["lines"]):
            for f, dec in (("qty", False), ("unit", True), ("amount", True)):
                for v in digits(l[f], dec): q = copy.deepcopy(t); q["lines"][i][f] = v; test("one digit wrong in a " + {"qty": "quantity", "unit": "unit price", "amount": "line amount"}[f], q)
            q = copy.deepcopy(t); q["lines"][i]["qty"], q["lines"][i]["unit"] = l["unit"], l["qty"]; test("quantity and unit price swapped", q)
            q = copy.deepcopy(t); del q["lines"][i]; test("a line left out", q)
        for f in ("subtotal", "tax", "total"):
            for v in digits(t[f], True): q = copy.deepcopy(t); q[f] = v; test("one digit wrong in the " + f, q)
        for i in range(1, 5):
            for e in "0123456789":
                if e != t["number"][i]: q = copy.deepcopy(t); q["number"] = t["number"][:i] + e + t["number"][i + 1:]; test("one digit wrong in the invoice number", q)
    return {k: {"accepted": a, "tried": n} for k, (a, n) in out.items()}

def main(llm=None, n=32):
    sys.stdout.reconfigure(encoding="utf-8")
    r = random.Random(21); X = [make(i, r) for i in range(n)]; f = HERE / "results.json"
    if llm is None and ("--model" in sys.argv or not f.exists()):
        sys.path.insert(0, str(HERE.parents[1] / "research/applied-category-theory/code")); from local_llm import LLM; llm = LLM()
    out = llm.generate([prompt(x) for x in X], max_new_tokens=190, batch=8) if llm is not None else [q["raw"] for q in json.loads(f.read_text(encoding="utf-8"))["rows"]]
    rows = []; strict = [0, 0]
    for x, g in zip(X, out):
        d = parse(g, True); c = checks(d); strict[0] += len(c) == 4 and all(c.values()); strict[1] += same(d, x["truth"])[1]
        d = parse(g); c = checks(d); ok = len(c) == 4 and all(c.values()); num_ok, money_ok = same(d, x["truth"])
        rows.append({"layout": x["layout"], "text": x["text"], "truth": x["truth"], "raw": g, "read": d, "checks": c, "accepted": ok, "number_right": num_ok, "money_right": money_ok})
    acc = [q for q in rows if q["accepted"]]; rej = [q for q in rows if not q["accepted"]]
    s = {"invoices": n, "strict": {"accepted": strict[0], "money_right": strict[1]}, "money_right": sum(q["money_right"] for q in rows), "accepted": len(acc), "accepted_money_right": sum(q["money_right"] for q in acc), "sent_to_person": len(rej),
         "sent_but_right": sum(q["money_right"] for q in rej), "accepted_number_wrong": sum(not q["number_right"] for q in acc),
         "by_layout": {k: [sum(q["money_right"] for q in rows if q["layout"] == k), sum(q["layout"] == k for q in rows)] for k in range(4)}, "blind_spots": blind_spots(X), "rows": rows}
    f.write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8"); print("invoices", {k: v for k, v in s.items() if k != "rows"}, flush=True)
    return s

if __name__ == "__main__":
    main()

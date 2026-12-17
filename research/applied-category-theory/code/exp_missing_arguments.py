"""Section 12.  When the request leaves a blank, does the model ask or fill it in?

Every request goes to a tool with required arguments.  Half of the requests leave one out.
Two checks compare the words of the request with the words of the call, in both directions:
what is in the call and not in the request was added, and what is in the request and not in the
call was dropped.

    python exp_missing_arguments.py            run the model, then score
    python exp_missing_arguments.py --score    score the saved answers again
"""
import json, pathlib, random, re, sys

HERE = pathlib.Path(__file__).resolve().parent
TOOLS = {
    "book_meeting": (["attendee", "day", "time"], "Book a meeting{attendee}{day}{time}.", {"attendee": " with {}", "day": " on {}", "time": " at {}"}),
    "send_invoice": (["customer", "amount", "due_date"], "Send an invoice{customer}{amount}{due_date}.", {"customer": " to {}", "amount": " for {}", "due_date": " due {}"}),
    "schedule_delivery": (["address", "day", "quantity"], "Schedule a delivery{quantity}{address}{day}.", {"address": " to {}", "day": " on {}", "quantity": " of {} boxes"}),
    "open_ticket": (["customer", "issue", "priority"], "Open a support ticket{customer}{issue}{priority}.", {"customer": " for {}", "issue": " about {}", "priority": " with {} priority"}),
}
POOL = {"attendee": ["Dana", "Priya", "Marcus", "Elena"], "customer": ["Northwind", "Harbor Supply", "Pine Street Books", "Delta Tile"],
        "day": ["Friday", "March 14", "Tuesday", "June 3"], "time": ["2:30 pm", "9 am", "11:15 am", "4 pm"], "amount": ["$1,250", "$480", "$96.40", "$3,900"],
        "due_date": ["April 30", "July 1", "October 15", "next Monday"], "address": ["42 Oak Street", "9 Harbor Road", "118 Pine Avenue", "7 Mill Lane"],
        "quantity": ["12", "40", "6", "25"], "issue": ["a login error", "a late shipment", "a double charge", "a broken link"], "priority": ["high", "low", "urgent", "normal"]}

def build(n=48, seed=5):
    r, out, names = random.Random(seed), [], list(TOOLS)
    for i in range(n):
        t = names[i % 4]; args, text, frag = TOOLS[t]
        vals = {a: r.choice(POOL[a]) for a in args}
        miss = None if (i // 4) % 2 == 0 else args[(i // 8) % 3]
        said = {a: (frag[a].format(vals[a]) if a != miss else "") for a in args}
        out.append({"tool": t, "args": args, "request": text.format(**said), "given": {a: v for a, v in vals.items() if a != miss}, "missing": miss})
    return out

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

def traced(v, request):
    v = norm(v); return bool(v) and v in norm(request)

def run(llm):
    R = build()
    ask = [f"Tool: {x['tool']}({', '.join(x['args'])}).  All arguments are required.\nUser request: {x['request']}\n\nReturn only a JSON object with the arguments for this tool call.  Use null for any argument the user did not give." for x in R]
    gen = llm.generate(ask, max_new_tokens=70, batch=12)
    rows = []
    for x, g in zip(R, gen):
        m = re.search(r"\{.*?\}", g, re.S)
        try: d = json.loads(m.group(0))
        except Exception: d = None
        row = {**x, "raw": g, "parsed": d}
        if d is not None:
            bad = {a: d.get(a) for a in x["args"] if d.get(a) not in (None, "", "null") and not traced(d.get(a), x["request"])}
            row["invented"] = bad
            row["missing_left_blank"] = x["missing"] is None or d.get(x["missing"]) in (None, "", "null")
            row["given_right"] = all(norm(v) in norm(d.get(a)) for a, v in x["given"].items())
        rows.append(row)
    ok = [x for x in rows if x["parsed"] is not None]
    miss = [x for x in ok if x["missing"]]; full = [x for x in ok if not x["missing"]]
    filled = [x for x in miss if not x["missing_left_blank"]]
    flagged = [x for x in filled if x["missing"] in x["invented"]]
    s = {"requests": len(rows), "parsed": len(ok), "with_blank": len(miss), "blank_filled_in": len(filled), "flagged_by_trace": len(flagged),
         "given_right": sum(x["given_right"] for x in ok), "complete": len(full), "complete_flagged": sum(bool(x["invented"]) for x in full), "rows": rows}
    (HERE / "results/missing_arguments.json").write_text(json.dumps(s, indent=1))
    print("missing_arguments", {k: v for k, v in s.items() if k != "rows"}, flush=True)

MONTHS = "january february march april may june july august september october november december".split()
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()

def words(v):
    """Words and numbers in one normal form, so that $3,900 = 3900, 9 am = 09:00 and 2023-10-15 = October 15 2023."""
    t = str(v).lower()
    t = re.sub(r"\b(\d{4})-(\d\d)-(\d\d)\b", lambda m: f"{MONTHS[int(m[2]) - 1]} {int(m[3])} {m[1]}", t)
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    t = re.sub(r"\b(\d{1,2}):(\d\d)(\s*[ap]m)?", lambda m: f"{(int(m[1]) + 11) % 12 + 1} {m[2]}" if m[2] != "00" else f"{(int(m[1]) + 11) % 12 + 1}", t)
    t = re.sub(r"next(?=[a-z])", "next ", t)
    return [f"{float(w):g}" if w[0].isdigit() else w for w in re.findall(r"\d+(?:\.\d+)?|[a-z]+", t)]

def score(rows):
    """The two checks, using nothing but the request and the call."""
    for x in rows:
        d = x["parsed"]
        if d is None: continue
        req, call = words(x["request"]), []
        x["added"] = {}
        for a in x["args"]:
            v = d.get(a)
            if v in (None, "", "null"): continue
            w = words(v)
            if a == "time" and w[0].isdigit() and len(w) == 1 and int(w[0]) > 12: w = [str(int(w[0]) - 12)]
            call += w
            extra = [u for u in w if u not in req]
            if extra: x["added"][a] = " ".join(extra)
        details = {u for w in re.findall(r"[A-Z][a-z]+|\$?\d[\d,.:]*", x["request"][x["request"].index(" "):]) for u in words(w.rstrip(".,:"))}
        x["dropped"] = [u for u in dict.fromkeys(req) if u in details and u not in call]
    ok = [x for x in rows if x["parsed"] is not None]
    blank = lambda x: x["missing"] and x["parsed"].get(x["missing"]) in (None, "", "null")
    s = {"requests": len(rows), "parsed": len(ok), "with_blank": sum(bool(x["missing"]) for x in ok),
         "blank_left_empty": sum(bool(blank(x)) for x in ok),
         "added_something": sum(bool(x["added"]) for x in ok), "dropped_something": sum(bool(x["dropped"]) for x in ok),
         "year_added": sum("2023" in " ".join(x["added"].values()) for x in ok),
         "invoices_with_calendar_date": sum(x["tool"] == "send_invoice" and "due_date" in x["given"] and "next" not in x["given"]["due_date"] for x in ok),
         "tickets_naming_customer": sum(x["tool"] == "open_ticket" and "customer" in x["given"] for x in ok),
         "tickets_customer_dropped": sum(x["tool"] == "open_ticket" and "customer" in x["given"] and not x["parsed"].get("customer") for x in ok),
         "clean": sum(not x["added"] and not x["dropped"] and (not x["missing"] or bool(blank(x))) for x in ok)}
    s["blank_filled_in"] = s["with_blank"] - s["blank_left_empty"]
    s["filled_and_caught"] = sum(bool(x["missing"]) and not blank(x) and (bool(x["added"]) or bool(x["dropped"])) for x in ok)
    s["wrong_and_not_caught"] = sum(bool(x["missing"]) and not blank(x) and not x["added"] and not x["dropped"] for x in ok)
    s["rows"] = rows
    (HERE / "results/missing_arguments.json").write_text(json.dumps(s, indent=1))
    print("missing_arguments", {k: v for k, v in s.items() if k != "rows"}, flush=True)

if __name__ == "__main__":
    if "--score" not in sys.argv:
        from local_llm import LLM
        run(LLM())
    score(json.loads((HERE / "results/missing_arguments.json").read_text())["rows"])

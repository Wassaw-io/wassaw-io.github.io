"""Kill an order workflow at every possible moment and count what the customer sees.

Part 1 runs the workflow in a separate process, ends that process with os._exit at one chosen point,
starts it again until it finishes, and reads the vendor's ledger.  Every step and every point within a
step is tried, for four ways of writing the same workflow.  Part 2 repeats this with random crashes on
20,000 orders in memory.

    python experiment.py        # standard library only, about a minute

The four versions
  restart : on a crash, start the order again from the first step
  giveup  : on a crash, mark the order failed and never retry
  journal : write each finished step to a table, skip finished steps after a crash
  keyed   : the journal, plus a key sent with every call so the vendor can refuse a repeat
"""
import json, os, pathlib, random, sqlite3, subprocess, sys, tempfile, collections
HERE = pathlib.Path(__file__).resolve().parent
STEPS = ["reserve stock", "charge card", "buy shipping label", "email receipt", "post to the books"]
POINTS = ["before", "after call", "after journal"]          # where in a step the process can die
MODES = ["restart", "giveup", "journal", "keyed"]

def vendor(db, order, step, key):
    """The outside world.  It records every call it accepts, and refuses a key it has seen."""
    if key is not None and db.execute("select 1 from ledger where key=?", (key,)).fetchone(): return "already done"
    db.execute("insert into ledger values (?,?,?)", (order, step, key)); db.commit(); return "done"

def worker(path, mode, order, die):
    """One process lifetime.  die = 'step:point' for the first lifetime, '' afterwards."""
    db = sqlite3.connect(path); ds, dp = (die.split(":") + [""])[:2] if die else ("", "")
    if mode == "giveup":
        if db.execute("select 1 from started where o=?", (order,)).fetchone(): return
        db.execute("insert into started values (?)", (order,)); db.commit()
    for i, step in enumerate(STEPS):
        if mode in ("journal", "keyed") and db.execute("select 1 from journal where o=? and s=?", (order, i)).fetchone(): continue
        if ds == str(i) and dp == "0": os._exit(9)
        vendor(db, order, step, f"{order}/{i}" if mode == "keyed" else None)
        if ds == str(i) and dp == "1": os._exit(9)
        db.execute("insert into journal values (?,?)", (order, i)); db.commit()
        if ds == str(i) and dp == "2": os._exit(9)
    db.execute("insert into finished values (?)", (order,)); db.commit()

def part1():
    out = {m: {} for m in MODES}; kills = 0
    with tempfile.TemporaryDirectory() as tmp:
        for m in MODES:
            for s in range(len(STEPS)):
                for p in range(len(POINTS)):
                    path = os.path.join(tmp, f"{m}{s}{p}.db"); db = sqlite3.connect(path)
                    db.executescript("create table ledger(o,s,key); create table journal(o,s); create table started(o); create table finished(o);"); db.commit(); db.close()
                    a = subprocess.run([sys.executable, __file__, "--worker", path, m, "1", f"{s}:{p}"]); assert a.returncode == 9; kills += 1
                    b = subprocess.run([sys.executable, __file__, "--worker", path, m, "1", ""]); assert b.returncode == 0
                    db = sqlite3.connect(path); c = collections.Counter(x[0] for x in db.execute("select s from ledger")); db.close()
                    out[m][f"{s}:{p}"] = [c.get(x, 0) for x in STEPS]
    return out, kills

def part2(orders=20000, crash=0.02, seed=0):
    out = {}
    for m in MODES:
        r = random.Random(seed); tot = collections.Counter()
        for _ in range(orders):
            led, done, alive = collections.Counter(), set(), True
            while alive:
                i = 0; died = False
                while i < len(STEPS):
                    if m in ("journal", "keyed") and i in done: i += 1; continue
                    if r.random() < crash: died = True; break
                    if not (m == "keyed" and led[i]): led[i] += 1
                    if r.random() < crash: died = True; break
                    done.add(i)
                    if r.random() < crash: died = True; break
                    i += 1
                tot["crashes"] += died
                if not died: tot["finished"] += 1; alive = False
                elif m == "giveup": alive = False
            tot["double charge"] += led[1] > 1; tot["charged, never shipped"] += led[1] >= 1 and led[2] == 0
            tot["never charged"] += led[1] == 0; tot["repeat email"] += led[3] > 1; tot["all five exactly once"] += all(led[k] == 1 for k in range(5))
        out[m] = dict(tot)
    return out

if __name__ == "__main__":
    if "--worker" in sys.argv: i = sys.argv.index("--worker"); worker(*sys.argv[i + 1:i + 5]); sys.exit(0)
    p1, kills = part1(); p2 = part2()
    summary = {m: dict(clean=sum(all(v == 1 for v in row) for row in p1[m].values()), repeats=sum(any(v > 1 for v in row) for row in p1[m].values()), missing=sum(any(v == 0 for v in row) for row in p1[m].values()), double_charge=sum(row[1] > 1 for row in p1[m].values())) for m in MODES}
    res = dict(steps=STEPS, points=POINTS, kill_points=len(STEPS) * len(POINTS), processes_killed=kills, exhaustive=p1, summary=summary, random=dict(orders=20000, crash_chance=0.02, by_version=p2))
    (HERE / "results.json").write_text(json.dumps(res, indent=1)); print(json.dumps(dict(summary=summary, random=p2, killed=kills), indent=1))

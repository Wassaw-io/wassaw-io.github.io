"""Does a query that gets the right answer on the sample data get the right answer?

A small open language model writes SQL for 40 plain-English questions about a two-table
shop database.  Each query is compared with a reference query in two ways:
  1. on one realistic sample database (what most teams do by eye)
  2. on thousands of tiny databases with awkward contents: ties, NULLs, customers with no
     orders, repeated names, boundary values
A query that matches on (1) and fails on (2) is wrong, and the smallest database where the
two differ is the thing to show a person.

    python experiment.py           # uses cached generations in results.json if present
    python experiment.py --model   # runs the language model again
"""
import collections, itertools, json, pathlib, random, re, sqlite3, sys

HERE = pathlib.Path(__file__).resolve().parent
SCHEMA = """CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, status TEXT, order_date TEXT);"""
NOTES = "status is 'paid', 'open' or 'cancelled'.  order_date is text like '2026-03-14'.  city and amount can be NULL."

Q = [
 ("How many customers are there?", "SELECT COUNT(*) FROM customers"),
 ("How many customers have placed at least one order?", "SELECT COUNT(DISTINCT customer_id) FROM orders WHERE customer_id IN (SELECT id FROM customers)"),
 ("List the names of customers who have never placed an order.", "SELECT name FROM customers c WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id=c.id)"),
 ("What is the total amount of paid orders?", "SELECT SUM(amount) FROM orders WHERE status='paid'"),
 ("How many orders were not cancelled?", "SELECT COUNT(*) FROM orders WHERE status<>'cancelled'"),
 ("List each customer id and name with the number of orders they placed, including customers with zero orders.", "SELECT c.id,c.name,COUNT(o.id) FROM customers c LEFT JOIN orders o ON o.customer_id=c.id GROUP BY c.id,c.name"),
 ("What is the largest order amount?", "SELECT MAX(amount) FROM orders"),
 ("List the ids of all orders that have the largest amount.", "SELECT id FROM orders WHERE amount=(SELECT MAX(amount) FROM orders)"),
 ("How many different cities do customers live in?", "SELECT COUNT(DISTINCT city) FROM customers"),
 ("How many customers have no city on record?", "SELECT COUNT(*) FROM customers WHERE city IS NULL"),
 ("List the names of customers in Tampa who have an open order.", "SELECT c.name FROM customers c WHERE c.city='Tampa' AND EXISTS (SELECT 1 FROM orders o WHERE o.customer_id=c.id AND o.status='open')"),
 ("How many orders were placed in March 2026?", "SELECT COUNT(*) FROM orders WHERE order_date LIKE '2026-03-%'"),
 ("What is the average amount of an order?", "SELECT AVG(amount) FROM orders"),
 ("What is the average number of orders per customer, counting customers with zero orders?", "SELECT 1.0*(SELECT COUNT(*) FROM orders o WHERE EXISTS (SELECT 1 FROM customers c WHERE c.id=o.customer_id))/(SELECT COUNT(*) FROM customers)"),
 ("List the ids of customers whose paid orders add up to more than 100 dollars.", "SELECT customer_id FROM orders WHERE status='paid' GROUP BY customer_id HAVING SUM(amount)>100"),
 ("List the ids of orders with an amount of at least 50 dollars.", "SELECT id FROM orders WHERE amount>=50"),
 ("How many orders does each status have?", "SELECT status,COUNT(*) FROM orders GROUP BY status"),
 ("List the ids of customers who have both a paid order and a cancelled order.", "SELECT id FROM customers c WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id=c.id AND o.status='paid') AND EXISTS (SELECT 1 FROM orders o WHERE o.customer_id=c.id AND o.status='cancelled')"),
 ("List the ids of customers who have orders but no paid orders.", "SELECT id FROM customers c WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id=c.id) AND NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id=c.id AND o.status='paid')"),
 ("What is the date of the most recent order for each customer id?", "SELECT customer_id,MAX(order_date) FROM orders GROUP BY customer_id"),
 ("How many customers live in Tampa or Orlando?", "SELECT COUNT(*) FROM customers WHERE city IN ('Tampa','Orlando')"),
 ("How many customers do not live in Tampa, counting customers with no city on record?", "SELECT COUNT(*) FROM customers WHERE city IS NOT 'Tampa'"),
 ("List the names that are shared by more than one customer.", "SELECT name FROM customers GROUP BY name HAVING COUNT(*)>1"),
 ("What is the total paid amount for each city?", "SELECT c.city,SUM(o.amount) FROM customers c JOIN orders o ON o.customer_id=c.id WHERE o.status='paid' GROUP BY c.city"),
 ("How many orders have no amount recorded?", "SELECT COUNT(*) FROM orders WHERE amount IS NULL"),
 ("List the ids of customers who placed more than one order.", "SELECT customer_id FROM orders GROUP BY customer_id HAVING COUNT(*)>1"),
 ("What is the second largest distinct order amount?", "SELECT MAX(amount) FROM orders WHERE amount<(SELECT MAX(amount) FROM orders)"),
 ("List the ids of customers who placed an order on or after 2026-03-01.", "SELECT DISTINCT customer_id FROM orders WHERE order_date>='2026-03-01'"),
 ("What fraction of all orders are paid?", "SELECT 1.0*SUM(status='paid')/COUNT(*) FROM orders"),
 ("What is the average amount per customer id, counting paid orders only?", "SELECT customer_id,AVG(amount) FROM orders WHERE status='paid' GROUP BY customer_id"),
 ("List the ids of orders larger than the average order amount.", "SELECT id FROM orders WHERE amount>(SELECT AVG(amount) FROM orders)"),
 ("How many customers have at least two paid orders?", "SELECT COUNT(*) FROM (SELECT customer_id FROM orders WHERE status='paid' GROUP BY customer_id HAVING COUNT(*)>=2)"),
 ("List the cities that have more than one customer.", "SELECT city FROM customers WHERE city IS NOT NULL GROUP BY city HAVING COUNT(*)>1"),
 ("List the ids of the customers with the most orders, including ties.", "SELECT customer_id FROM orders GROUP BY customer_id HAVING COUNT(*)=(SELECT MAX(n) FROM (SELECT COUNT(*) n FROM orders GROUP BY customer_id))"),
 ("What is the total amount of orders that are open or paid?", "SELECT SUM(amount) FROM orders WHERE status IN ('open','paid')"),
 ("How many customers have only cancelled orders?", "SELECT COUNT(*) FROM customers c WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id=c.id) AND NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id=c.id AND o.status<>'cancelled')"),
 ("List each order id with the name of the customer who placed it.", "SELECT o.id,c.name FROM orders o JOIN customers c ON c.id=o.customer_id"),
 ("How many orders did customers in Tampa place?", "SELECT COUNT(*) FROM orders o JOIN customers c ON c.id=o.customer_id WHERE c.city='Tampa'"),
 ("What is the smallest paid order amount?", "SELECT MIN(amount) FROM orders WHERE status='paid'"),
 ("List the ids of customers who live in the same city as another customer.", "SELECT id FROM customers c WHERE EXISTS (SELECT 1 FROM customers d WHERE d.city=c.city AND d.id<>c.id)"),
]

SAMPLE = ([(1,"Ana","Tampa"),(2,"Ben","Orlando"),(3,"Cleo","Tampa"),(4,"Dev","Miami"),(5,"Eli","Orlando"),(6,"Fay","Ocala")],
 [(1,1,120.0,"paid","2026-01-12"),(2,1,35.5,"paid","2026-02-03"),(3,2,80.0,"open","2026-03-09"),(4,3,210.0,"paid","2026-03-14"),(5,3,15.0,"cancelled","2026-03-20"),
  (6,4,64.0,"paid","2026-02-22"),(7,5,99.0,"cancelled","2026-01-30"),(8,5,42.0,"paid","2026-04-02"),(9,2,18.0,"paid","2026-04-11"),(10,1,55.0,"open","2026-04-15")])

def db(cust, orders):
    con = sqlite3.connect(":memory:"); con.executescript(SCHEMA)
    con.executemany("INSERT INTO customers VALUES (?,?,?)", cust); con.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", orders)
    return con

def tiny(n, seed):
    """Tiny databases in order of size, so the first one that separates two queries is a small one."""
    r, out = random.Random(seed), []
    for size in range(0, 7):
        for _ in range(n // 7):
            nc = r.randint(0, min(3, size)); no = size - nc
            cust = [(i + 1, r.choice(["Ana", "Ben"]), r.choice(["Tampa", "Orlando", None])) for i in range(nc)]
            orders = [(i + 1, r.randint(1, max(1, nc)) if nc else 1, r.choice([20.0, 50.0, 50.0, 100.0, 130.0, None]), r.choice(["paid", "open", "cancelled"]), r.choice(["2026-02-28", "2026-03-01", "2026-03-31", "2026-04-01"])) for i in range(no)]
            if nc or not no: out.append((cust, orders))
    return out

def ans(con, sql):
    rows = con.execute(sql).fetchmany(500)
    f = lambda v: round(v, 6) if isinstance(v, float) else v
    return collections.Counter(tuple(float(f(v)) if isinstance(v, (int, float)) else v for v in r) for r in rows)

def clean(g):
    m = re.search(r"```(?:sql)?\s*(.*?)```", g, re.S | re.I); s = (m.group(1) if m else g).strip()
    s = s.split(";")[0].strip(); i = re.search(r"\b(SELECT|WITH)\b", s, re.I)
    return s[i.start():] if i else s

def ask_model():
    sys.path.insert(0, str(HERE.parents[1] / "research/applied-category-theory/code"))
    from local_llm import LLM
    return run_model(LLM())

def run_model(llm):
    p = [f"SQLite schema:\n{SCHEMA}\n{NOTES}\n\nWrite one SQLite query that answers: {q}\nReturn only the SQL." for q, _ in Q]
    return [clean(g) for g in llm.generate(p, max_new_tokens=130, batch=8)]

def evaluate(sqls, n=7000, seed=3):
    tests = [(d, db(*d)) for d in tiny(n, seed)]; samp = db(*SAMPLE); rows = []
    for (q, ref), s in zip(Q, sqls):
        row = {"question": q, "reference": ref, "query": s}
        try: got = ans(samp, s); row["runs"] = True
        except Exception as e: row.update(runs=False, error=str(e)[:120]); rows.append(row); continue
        row["matches_sample"] = got == ans(samp, ref)
        witness = None
        for d, con in tests:
            a, b = ans(con, ref), None
            try: b = ans(con, s)
            except Exception: pass
            if a != b:
                witness = {"customers": d[0], "orders": d[1], "reference_answer": [list(k) for k in a.elements()], "query_answer": [list(k) for k in b.elements()] if b is not None else "error"}; break
        row["witness"] = witness; rows.append(row)
    run = [r for r in rows if r["runs"]]; ms = [r for r in run if r["matches_sample"]]
    bad = [r for r in ms if r["witness"]]
    return {"questions": len(rows), "run": len(run), "match_sample": len(ms), "match_sample_but_wrong": len(bad), "right_everywhere": len(ms) - len(bad),
            "tiny_databases": len(tests), "witness_rows": [len(r["witness"]["customers"]) + len(r["witness"]["orders"]) for r in bad], "rows": rows}

def main(llm=None):
    f = HERE / "results.json"
    if llm is not None: sqls = run_model(llm)
    elif "--model" in sys.argv or not f.exists(): sqls = ask_model()
    else: sqls = [r["query"] for r in json.loads(f.read_text())["rows"]]
    s = evaluate(sqls); f.write_text(json.dumps(s, indent=1))
    print("sql", {k: v for k, v in s.items() if k != "rows"}, flush=True)
    return s

if __name__ == "__main__":
    main()

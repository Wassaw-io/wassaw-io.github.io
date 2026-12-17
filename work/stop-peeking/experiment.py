"""What checking an A/B test every day does to its error rate, and a boundary that allows it.

Simulates many tests of two page versions, looks at each one once a day, and compares three rules:
  daily  : declare a winner the first day the usual z test passes 1.96
  fixed  : look once, on the last day
  anytime: declare a winner the first day the statistic passes a normal-mixture boundary,
           which is valid at every look (Robbins 1970; Howard et al. 2021; Waudby-Smith et al. 2021)

    python experiment.py        # numpy only, under a minute
"""
import json, math, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
DAYS, PER_DAY, BASE, ALPHA = 42, 400, 0.05, 0.05         # visitors per version per day, baseline conversion
TESTS = 40000

def boundary(n, n_star, alpha=ALPHA):
    """|z| limit after n visitors per version, tightest near n_star.  Valid at all n at once."""
    # S_n / sigma with mixture variance rho^2:  |S_n| < sqrt((n + 1/rho^2) * (log(n rho^2 + 1) - 2 log(alpha)))
    rho2 = (-2 * math.log(alpha) + math.log(-2 * math.log(alpha) + 1)) / n_star
    return np.sqrt((n * rho2 + 1) / (n * rho2) * (np.log(n * rho2 + 1) - 2 * math.log(alpha)))

def simulate(lift, tests, seed):
    r = np.random.default_rng(seed)
    a = r.binomial(PER_DAY, BASE, (tests, DAYS)).cumsum(1); b = r.binomial(PER_DAY, BASE * (1 + lift), (tests, DAYS)).cumsum(1)
    n = np.arange(1, DAYS + 1) * PER_DAY; pa, pb = a / n, b / n
    sd = np.sqrt(np.maximum(pa * (1 - pa) + pb * (1 - pb), 1e-12) / n)
    return (pb - pa) / sd, n

def rules(z, n):
    lim = boundary(n, n_star=PER_DAY * DAYS / 2)
    hit = {"daily": np.abs(z) > 1.96, "anytime": np.abs(z) > lim}
    out = {}
    for k, h in hit.items():
        any_ = h.any(1); first = np.where(any_, h.argmax(1), DAYS - 1)
        right = any_ & (z[np.arange(len(z)), first] > 0)
        out[k] = dict(declared=float(any_.mean()), declared_b=float(right.mean()), mean_days=float((first + 1).mean()))
    f = np.abs(z[:, -1]) > 1.96
    out["fixed"] = dict(declared=float(f.mean()), declared_b=float((f & (z[:, -1] > 0)).mean()), mean_days=float(DAYS))
    return out

z0, n = simulate(0.0, TESTS, 1)
looks = {}
for every in (42, 21, 14, 7, 3, 2, 1):
    d = np.arange(every - 1, DAYS, every); looks[str(len(d))] = float((np.abs(z0[:, d]) > 1.96).any(1).mean())
res = dict(days=DAYS, per_day=PER_DAY, base=BASE, tests=TESTS, no_difference=rules(z0, n), false_alarms_by_looks=looks,
           lifts={str(l): rules(simulate(l, TESTS // 2, 2 + i)[0], n) for i, l in enumerate((0.05, 0.10, 0.15, 0.20, 0.30, 0.40))},
           boundary=[round(float(v), 4) for v in boundary(n, PER_DAY * DAYS / 2)])
# longer horizons: the daily rule keeps getting worse, the anytime rule does not
r = np.random.default_rng(9); T = 20000; long = {}
inc = r.standard_normal((T, 365)).cumsum(1) / np.sqrt(np.arange(1, 366)); nn = np.arange(1, 366) * PER_DAY; lim = boundary(nn, PER_DAY * DAYS / 2)
for d in (7, 14, 42, 90, 180, 365): long[str(d)] = dict(daily=float((np.abs(inc[:, :d]) > 1.96).any(1).mean()), anytime=float((np.abs(inc[:, :d]) > lim[:d]).any(1).mean()))
res["by_horizon"] = long
(HERE / "results.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))

"""Pretrained forecasting models against three spreadsheet-level baselines on US business series.

Eleven monthly series, not seasonally adjusted, from the US Census Bureau and the Bureau of Economic Analysis,
downloaded from FRED (for example https://fred.stlouisfed.org/graph/fredgraph.csv?id=RSXFSN).  For each of five
Octobers the models see everything up to that month and forecast the next twelve months.  No model is trained
or tuned on these series.

    pip install chronos-forecasting "git+https://github.com/mistralai/timestral.git"
    python experiment.py --data DIR          # DIR holds <series id>.csv files; about five minutes on a laptop CPU
"""
import argparse, json, pathlib, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize
warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--threads", type=int, default=4); a = ap.parse_args()
NAMES = {"RSXFSN": "Retail, total", "MRTSSM4453USN": "Beer, wine and liquor stores", "MRTSSM722USN": "Restaurants and bars", "MRTSSM45111USN": "Sporting goods stores",
         "MRTSSM448USN": "Clothing stores", "MRTSSM444USN": "Building and garden stores", "MRTSSM4541USN": "Online and mail order", "MRTSSM452USN": "General merchandise stores",
         "MRTSSM451211USN": "Book stores", "TOTALNSA": "Vehicles sold", "HOUSTNSA": "Housing starts"}
H = 12; ENDS = ["2021-10-01", "2022-10-01", "2023-10-01", "2024-10-01", "2025-10-01"]
def read(s):
    d = pd.read_csv(pathlib.Path(a.data) / f"{s}.csv"); d.columns = ["t", "y"]; d["t"] = pd.to_datetime(d["t"]); d["y"] = pd.to_numeric(d["y"], errors="coerce")
    return d.dropna().set_index("t")["y"].astype(float)
S = {k: read(k) for k in NAMES}

def same_month(y): return y[-12:]
def with_growth(y): return y[-12:] * (y[-12:].sum() / y[-24:-12].sum())
def holt_winters(y):
    """Additive Holt-Winters with a damped trend on the log scale, last 12 years, parameters by least squares."""
    z = np.log(y[-144:]); m = 12
    def run(p, out=False):
        al, be, ga = 1 / (1 + np.exp(-p[:3])); ph = 0.8 + 0.2 / (1 + np.exp(-p[3])); l = z[:m].mean(); b = (z[m:2 * m].mean() - z[:m].mean()) / m; s = list(z[:m] - l); e = 0.0
        for t in range(m, len(z)):
            f = l + ph * b + s[t - m]; err = z[t] - f; e += err * err; l0 = l; l = l + ph * b + al * err; b = ph * b + al * be * err; s.append(s[t - m] + ga * (1 - al) * err)
        if not out: return e
        g = np.cumsum(ph ** np.arange(1, H + 1)); return np.exp(l + g * b + np.array([s[len(z) - m + h] for h in range(H)]))
    best = min((minimize(run, x0, method="Nelder-Mead", options=dict(maxiter=600)) for x0 in ([-1, -3, -2, 2], [0, -4, -1, 0])), key=lambda r: r.fun)
    return run(best.x, True)

cases = [(s, e) for s in NAMES for e in ENDS]; ctx = {c: S[c[0]][: c[1]].values for c in cases}
act = {c: S[c[0]][pd.Timestamp(c[1]) + pd.offsets.MonthBegin(1):].values[:H] for c in cases}; assert all(len(v) == H for v in act.values())
F = {n: {c: f(ctx[c]) for c in cases} for n, f in (("Same month last year", same_month), ("Last year plus growth", with_growth), ("Holt-Winters", holt_winters))}
Q = {}; secs = {}
import torch; torch.set_num_threads(a.threads)
def chronos(cls, repo, name):
    p = cls.from_pretrained(repo, device_map="cpu"); F[name] = {}; Q[name] = {}; t = time.time()
    df = pd.concat([pd.DataFrame({"id": f"{s}|{e}", "timestamp": S[s][:e].index, "target": S[s][:e].values}) for s, e in cases])
    o = p.predict_df(df, prediction_length=H, quantile_levels=[0.1, 0.5, 0.9], id_column="id", timestamp_column="timestamp", target="target")
    for k, g in o.groupby("id"):
        c = tuple(k.split("|")); g = g.sort_values("timestamp"); F[name][c] = g["0.5"].values.astype(float); Q[name][c] = (g["0.1"].values.astype(float), g["0.9"].values.astype(float))
    secs[name] = (time.time() - t) / len(cases); print(name, f"{secs[name]:.2f}s per forecast", flush=True)
from chronos import Chronos2Pipeline, Chronos3Pipeline
chronos(Chronos2Pipeline, "amazon/chronos-2", "Chronos-2"); chronos(Chronos3Pipeline, "amazon/chronos-3-small", "Chronos-3 small")
from timestral import TimestralForecaster
f = TimestralForecaster.from_pretrained("mistralai/Timestral-28M"); t = time.time(); F["Timestral 28M"] = {}; Q["Timestral 28M"] = {}
for c in cases:
    o = f.forecast(ctx[c][None, None, :].astype(np.float32), prediction_length=H); F["Timestral 28M"][c] = np.asarray(o.median)[0, 0].astype(float)
    Q["Timestral 28M"][c] = (np.asarray(o.quantile(0.1))[0, 0].astype(float), np.asarray(o.quantile(0.9))[0, 0].astype(float))
secs["Timestral 28M"] = (time.time() - t) / len(cases)
mape = lambda f, y: float(np.mean(np.abs(f - y) / y))
err = {n: {c: mape(F[n][c], act[c]) for c in cases} for n in F}
res = {"series": NAMES, "ends": ENDS, "forecasts": len(cases), "horizon": H, "seconds": {k: round(v, 3) for k, v in secs.items()},
  "error": {n: round(float(np.mean(list(err[n].values()))), 4) for n in F},
  "error_last": {n: round(float(np.mean([err[n][(s, ENDS[-1])] for s in NAMES])), 4) for n in F},
  "by_end": {n: [round(float(np.mean([err[n][(s, e)] for s in NAMES])), 4) for e in ENDS] for n in F},
  "by_series": {n: {s: round(float(np.mean([err[n][(s, e)] for e in ENDS])), 4) for s in NAMES} for n in F},
  "beats_growth": {n: int(sum(err[n][c] < err["Last year plus growth"][c] for c in cases)) for n in F},
  "coverage80": {n: round(float(np.mean([np.mean((act[c] >= Q[n][c][0]) & (act[c] <= Q[n][c][1])) for c in cases])), 4) for n in Q}}
# paired interval for the difference from the growth rule, resampling whole series because windows of one series move together
rng = np.random.default_rng(0); keys = list(NAMES); res["diff_vs_growth"] = {}
for n in F:
    d = np.array([np.mean([err[n][(s, e)] - err["Last year plus growth"][(s, e)] for e in ENDS]) for s in keys]); b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    res["diff_vs_growth"][n] = [round(float(d.mean()), 4), round(float(np.quantile(b, .05)), 4), round(float(np.quantile(b, .95)), 4)]
e = ENDS[-1]; res["game"] = {s: {"hist": [round(float(v), 1) for v in S[s][:e].values[-48:]], "actual": [round(float(v), 1) for v in act[(s, e)]],
   "f": {n: [round(float(v), 1) for v in F[n][(s, e)]] for n in F}, "q": {n: [[round(float(v), 1) for v in q] for q in Q[n][(s, e)]] for n in Q}} for s in NAMES}
(HERE / "results.json").write_text(json.dumps(res)); print(json.dumps({k: v for k, v in res.items() if k != "game"}, indent=1))

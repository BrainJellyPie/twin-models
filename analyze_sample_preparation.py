"""Scores with data preparation from the sample alone -> results/sample_preparation.json.  python analyze_sample_preparation.py RAWDIR"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_all_twins_experiments as R
from twinlib import forecast as F
from twinlib.load import arrays, load
from twinlib.stats import by_dataset, compare

RAW = sys.argv[1]
D = np.load(f"{HERE}/experiment_data_development.npy", allow_pickle=True).item()["S"]
M = np.load(f"{HERE}/experiment_data_test.npy", allow_pickle=True).item()
A = R.take(M["S"], M["S"]["sample"] == 0)
B = arrays(load(f"{RAW}/raw_sample_preparation", 500), 500)
assert len(A["E"]) == len(B["E"]) == 161 and np.array_equal(A["did"], B["did"]) and np.array_equal(A["kind"], B["kind"])
PA = {m: p[M["S"]["sample"] == 0] for m, p in M["P"].items()}
PB = R.forecasts(B, D, RAW)
np.save(f"{RAW}/sample_preparation_forecasts.npy", dict(S=B, P=PB), allow_pickle=True)
abl = tuple(m for m in PA if m.startswith("("))
out = {}
for nm, S, P in (("dataset", A, PA), ("sample", B, PB)):
    out[nm] = {k: compare({m: F.score(P[m], S["tE"], r) for m in PA}, S["did"], "Twins", abl)[0] for k, r in (("forecast_error", False), ("improvement_error", True))}
    cut, th = 1 - S["tE"][:, 3] / S["tE"][:, 0], np.arange(0.05, 0.501, 0.025)
    out[nm]["decisions"] = {m: float(np.mean([by_dataset((((1 - P[m][:, 3] / P[m][:, 0]) if m != "Last observed error" else 0 * cut) > t) == (cut > t), S["did"])[0].mean() for t in th])) for m in PA}
json.dump(out, open(f"{HERE}/results/sample_preparation.json", "w"), indent=1)

"""Image networks with hyperparameters chosen on the other three image datasets -> results/image_hyperparameters.json.  python tune_images.py RAWDIR"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cross_fit import tune
from run_all_twins_experiments import take
from twinlib import curves as Cv, forecast as F
from twinlib.load import arrays, load

I = arrays(load(f"{sys.argv[1]}/raw_img_2000", 2000), 2000, (1, 2, 4, 8, 16))
for k in ("E", "V", "C", "A", "Tr", "tE", "tC", "t4", "Dbig"):
    I[k] = I[k] * 10                                                 # Brier score summed over ten classes
P1, P0 = np.zeros_like(I["tE"]), np.zeros_like(I["tE"])
for d in np.unique(I["did"]):
    A, te = take(I, np.flatnonzero(I["did"] != d)), np.flatnonzero(I["did"] == d)
    A["did"] = np.array([f"{a}{b}" for a, b in zip(A["did"], A["kind"])])
    P1[te], P0[te] = F.twins(take(I, te), h=tune(A, "twins")), F.total_error_law(take(I, te), tune(A, "total_error_law"))
u = np.array([f"{a}|{b}" for a, b in zip(I["name"], I["kind"])])
s, q, E = I["n"] / I["n"][-1], I["T"] / I["n"][-1], I["E"]
out = {}
for m, P in {"Twins": F.twins(I), "Total-error law": F.total_error_law(I), "Twins, hyperparameters from images": P1, "Total-error law, hyperparameters from images": P0, "Gaussian process": Cv.clip(Cv.gp(s, E, q), E)}.items():
    out[m] = dict(forecast_error=float(np.mean([F.score(P, I["tE"])[u == a].mean() for a in np.unique(u)])), improvement_error=float(np.mean([F.score(P, I["tE"], True)[u == a].mean() for a in np.unique(u)])),
                  units={a: float(F.score(P, I["tE"])[u == a].mean()) for a in np.unique(u)})
    print(m, round(out[m]["forecast_error"], 3), round(out[m]["improvement_error"], 3))
json.dump(out, open(f"{HERE}/results/image_hyperparameters.json", "w"), indent=1)

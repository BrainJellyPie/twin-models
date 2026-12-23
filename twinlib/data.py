"""Public datasets from OpenML, with the preparation described in Supplementary Note 5."""
import json
import os
import urllib.request

import numpy as np
import pandas as pd

CACHE = os.environ.get("TWINS_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_cache"))

# Development datasets (Supplementary Table 22) from OpenML-CTR23, OpenML-CC18 and the Grinsztajn suites
DEVELOPMENT_1 = [44977, 44963, 44964, 44976, 44980, 44983, 44989, 44978, 44973, 45012, 44984, 151, 1120, 1590, 42477, 1489, 4534, 40701]
DEVELOPMENT_2_REGRESSION = [44137, 45047, 45046, 44063, 44990, 44979, 44134, 44992, 44993, 44139, 44146, 44969, 44065, 44068, 44133, 44981, 45043,
             44069, 44145, 44974, 44056, 44975, 44136, 45032]
DEVELOPMENT_2_BINARY = [45035, 1461, 44159, 44089, 45022, 44157, 45026, 44129, 45021, 1053, 44128, 1486, 23517, 45038]
DEVELOPMENT_2 = DEVELOPMENT_2_REGRESSION + DEVELOPMENT_2_BINARY
# Test datasets (Supplementary Table 23) from the AutoML Benchmark and OpenML-CC18. Outcomes with more than two classes are converted to
# binary outcomes, with the first half of the sorted class names against the second half.
TEST_REGRESSION = [41540, 4549, 42727, 42724, 42705]
TEST_BINARY = [4135, 42733, 41162, 42742, 41146]
TEST_MULTICLASS = [40668, 41167, 1475, 4538, 41027, 6, 42734, 28, 32, 182, 40685, 40499, 1497]
TEST = TEST_REGRESSION + TEST_BINARY + TEST_MULTICLASS
CLS = [151, 1120, 1590, 42477, 1489, 4534, 40701] + DEVELOPMENT_2_BINARY + TEST_BINARY + TEST_MULTICLASS
# Row identifiers and columns that repeat or contain the outcome
DROP = {1120: ["ID"], 42477: ["id"], 40701: ["phone_number"], 44974: ["id"], 44157: ["lineNo"], 44069: ["Run2", "Run3", "Run4"],
        44145: ["y2"], 44975: [f"energy{i}" for i in range(1, 17)]}


def raw(did):
    os.makedirs(CACHE, exist_ok=True)
    f, j = f"{CACHE}/{did}.parquet", f"{CACHE}/{did}.json"
    if not (os.path.exists(f) and os.path.exists(j)):
        d = json.load(urllib.request.urlopen(f"https://www.openml.org/api/v1/json/data/{did}", timeout=60))["data_set_description"]
        url = d.get("parquet_url") or f"https://data.openml.org/datasets/{int(did) // 10000:04d}/{int(did):04d}/dataset_{did}.pq"
        b = urllib.request.urlopen(url.replace("http://", "https://"), timeout=600).read()
        open(f, "wb").write(b)
        ign = d.get("ignore_attribute") or []
        json.dump({"name": d["name"], "target": d.get("default_target_attribute"), "ignore": ign if isinstance(ign, list) else [ign],
                   "rowid": d.get("row_id_attribute"), "bytes": len(b)}, open(j, "w"))
    D, m = pd.read_parquet(f), json.load(open(j))
    bad = set(DROP.get(int(did), [])) | set(m.get("ignore") or []) | {m.get("rowid")}
    return D.drop(columns=[c for c in D.columns if c in bad and c != m["target"]]), m


def dataset(did, max_rows=100000, seed=0, onehot_max=12):
    """X standardized and limited to 5 s.d.; y standardized; skewed outcomes are log-transformed first."""
    D, m = raw(did)
    t = m["target"]
    D = D.dropna(subset=[t])
    if len(D) > max_rows:
        D = D.sample(max_rows, random_state=seed)
    y, X, cols = D[t], D.drop(columns=[t]), []
    for c in X.columns:
        s = X[c]
        if s.dtype.name in ("category", "object", "string", "bool", "str") or not pd.api.types.is_numeric_dtype(s):
            k = s.astype(str)
            num = pd.to_numeric(k, errors="coerce")
            if num.notna().mean() > 0.95 and num.nunique() > 2:
                cols.append(num.fillna(num.median()).to_numpy(float)); continue
            v = k.value_counts()
            if len(v) == 2:
                cols.append((k == v.index[0]).to_numpy(float))
            elif len(v) <= onehot_max:
                cols += [(k == u).to_numpy(float) for u in v.index]
            else:
                cols.append(k.map(v).to_numpy(float))
        else:
            a = s.to_numpy(float)
            cols.append(np.where(np.isfinite(a), a, np.nanmedian(a)))
    X = np.stack(cols, 1)
    X = X[:, X.std(0) > 0]
    if int(did) in TEST_MULTICLASS:
        lv = sorted(y.astype(str).unique())
        y = y.astype(str).isin(lv[:len(lv) // 2]).to_numpy(float)
    elif y.nunique() == 2:
        y = (y.astype(str) == sorted(y.astype(str).unique())[1]).to_numpy(float)
    else:
        y = pd.to_numeric(y.astype(str), errors="coerce").to_numpy(float)
        z = (y - y.mean()) / y.std()
        if (z ** 3).mean() > 2:
            y = np.log(y - y.min() + np.median(y - y.min()) * 0.1 + 1e-9) if y.min() <= 0 else np.log(y)
    X = np.clip((X - X.mean(0)) / X.std(0), -5, 5).astype(np.float32)
    return X, ((y - y.mean()) / y.std()).astype(np.float32), m["name"]

"""Collect the stored predictions into arrays with one row per dataset, learner and sample."""
import glob
import os

import numpy as np

from .twins import statistics


def load(folder, N):
    rows = []
    for f in sorted(glob.glob(f"{folder}/*.npz")):
        if f.endswith(".tmp.npz"):
            continue
        Z = np.load(f, allow_pickle=False)
        G = {int(k[1:]): (Z[k], float(Z["ov" + k[1:]])) for k in Z.files if k.startswith("G")}
        for s in range(len(Z["pred"])):
            d = statistics(Z["pred"][s], Z["yt"][s], Z["tr"][s], N)
            d.update(did=int(Z["did"]), name=str(Z["name"]), kind=str(Z["kind"]), sample=s, cls=int(Z["cls"]), nrow=int(Z["nrow"]), ncol=int(Z["ncol"]), G=G)
            rows.append(d)
    return rows


def arrays(rows, N, mult=(1, 2, 4, 8, 16, 32)):
    """Measurements of all samples and the test errors. tE[:, j] is NaN where the dataset is too small."""
    S = {k: np.stack([r[k] for r in rows]) for k in ("E", "V", "C", "Tr", "A")}
    n = rows[0]["n"]
    T = N * np.array(mult, float)
    tE, tC, t4 = (np.full((len(rows), len(T)), np.nan) for _ in range(3))
    for i, r in enumerate(rows):
        for j, t in enumerate(T):
            if int(t) in r["G"]:
                g, ov = r["G"][int(t)]
                k = len(g)
                tE[i, j] = np.trace(g) / k
                if ov == 0:
                    tC[i, j] = (g.sum() - np.trace(g)) / k / (k - 1)
                    if k >= 4:
                        t4[i, j] = tE[i, j] / 4 + tC[i, j] * 3 / 4        # error of the average of four, unbiased over all quadruples
    S.update(n=n, T=T, tE=tE, tC=tC, t4=t4, did=np.array([r["did"] for r in rows]), kind=np.array([r["kind"] for r in rows]),
             sample=np.array([r["sample"] for r in rows]), name=np.array([r["name"] for r in rows]), cls=np.array([r["cls"] for r in rows]),
             ratio=np.array([r["ratio"] for r in rows]), kappa=np.array([r["kappa"] for r in rows]), Dbig=np.array([r["Dbig"] for r in rows]))
    return S

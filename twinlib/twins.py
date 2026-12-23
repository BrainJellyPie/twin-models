"""Shared and private part of the error inside a sample, from models trained on disjoint and on overlapping rows.

error           E(n) = mean (y - f_A)^2
shared part     C(n) = mean (y - f_A)(y - f_B)       twins A and B, trained on disjoint rows
private part    V(n) = mean (f_A - f_B)^2 / 2
kinship         D(r) = mean (f_A - f_S)^2 / 2        two models that share a fraction r of their rows; (1 - r) V <= D(r) <= V
"""
import numpy as np

from .measure import plan


def statistics(pred, yt, tr, N):
    """Measurements inside one sample from the stored held-out predictions. pred: [reps, fits, fold], yt: [reps, fold]."""
    P, sizes, kin = plan(N)
    R = yt[:, None, :] - pred
    mse = (R ** 2).mean(2)                                     # [reps, fits]
    n = np.array(sizes, float)
    ix = {s: [j for j, p in enumerate(P) if p[0] == s] for s in sizes}
    tw = {s: [j for j in ix[s] if P[j][2] == "twin"] for s in sizes}
    E = np.array([mse[:, ix[s]].mean() for s in sizes])
    Tr = np.array([tr[:, ix[s]].mean() for s in sizes])
    V, C, A, num, den = [], [], [], 0.0, 0.0
    d2 = lambda a, b: ((pred[:, a] - pred[:, b]) ** 2).mean() / 2
    for s in sizes[:7]:
        pr = [(a, b) for a in tw[s] for b in tw[s] if a < b]
        V.append(np.mean([d2(a, b) for a, b in pr]))
        C.append(np.mean([(R[:, a] * R[:, b]).mean() for a, b in pr]))
        if len(tw[s]) == 4:
            A.append((R[:, tw[s]].mean(1) ** 2).mean())        # error of the average of four separately trained models
        sib = [j for j in ix[s] if P[j][2] == "sib"]
        if sib:
            num += d2(tw[s][0], sib[0]) / V[-1]
            den += 1
    big = ix[sizes[7]]
    Dbig = d2(*big)
    ratio = num / den                                          # D(r) / V at the shared fraction of the two largest models
    kappa = float(np.clip(ratio, 1 - kin, 1))
    V.append(Dbig / kappa)
    return dict(n=n, E=E, V=np.array(V), C=np.array(C), Tr=Tr, A=np.array(A), kin=kin, ratio=float(ratio), kappa=kappa, Dbig=float(Dbig))

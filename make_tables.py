"""Write tables.txt from results/*.json.  python make_tables.py"""
import json
import os

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
J = lambda f: json.load(open(f"{HERE}/results/{f}.json"))
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))


def comparison(title, T):
    P(f"\n{title}")
    P(f"{'method':42s} {'error':>7s} {'95% CI':>17s} {'rank':>6s} {'better/worse':>13s} {'P':>9s} {'adjusted P':>11s}")
    for m, v in sorted(T.items(), key=lambda t: t[1]["mean"]):
        ci = f"[{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]"
        rank = f"{v['rank']:6.2f}" if "rank" in v else "     -"
        if m == "Twins":
            P(f"{m:42s} {v['mean']:7.4f} {ci:>17s} {rank}")
        else:
            adj = f"{v['holm']:11.2g}" if "holm" in v else "          -"
            P(f"{m:42s} {v['mean']:7.4f} {ci:>17s} {rank} {v['wins']:6d}/{v['losses']:<6d} {v['p']:9.2g} {adj}")


P("Better/worse gives the numbers of datasets on which Twins has a lower and a higher error. P values come from two-sided Wilcoxon signed-rank")
P("tests over datasets, with Holm adjustment over the competing methods. Names in parentheses are variants of Twins and boosting with twins.")
R, X, K, M, D, Q, E = J("forecasting")["test"], J("cross_fit"), J("kinship"), J("mechanism"), J("decisions"), J("scope"), J("supplementary")
S = np.load(f"{HERE}/experiment_data_test.npy", allow_pickle=True).item()["S"]
P("\nTest datasets")
P(f"{'OpenML ID':>9s}  {'name':42s} {'outcome':14s} {'largest size':>12s}")
for d in np.unique(S["did"]):
    i = np.flatnonzero(S["did"] == d)
    P(f"{d:9d}  {str(S['name'][i[0]])[:42]:42s} {'classification' if S['cls'][i[0]] else 'regression':14s} {int(S['T'][np.isfinite(S['tE'][i]).any(0)].max()):12,d}")
comparison("Forecast error, 23 test datasets", R["forecast_error"])
comparison("Improvement error, 23 test datasets", R["improvement_error"])
comparison("Forecast error for the average of four models, 14 test datasets", E["average"])
comparison("Excess error of the chosen learner at the largest size, 23 test datasets", R["selection"])
comparison("Forecast error, 79 datasets, five folds", X["forecast_error"])
comparison("Improvement error, 79 datasets, five folds", X["improvement_error"])

P("\nGradient boosting without and with the two measured parts")
a, b = "Boosting on development data", "(boosting on development data, with twins)"
c, d = "Boosting on the other folds", "(boosting on the other folds, with twins)"
for name, T, u, v in (("23 test datasets, forecast error", R["forecast_error_datasets"], a, b), ("23 test datasets, improvement error", R["improvement_error_datasets"], a, b),
                      ("79 datasets, forecast error", X["forecast_error_datasets"], c, d), ("79 datasets, improvement error", X["improvement_error_datasets"], c, d)):
    u, v = np.array(T[u]), np.array(T[v])
    P(f"{name:36s} {u.mean():.4f} {v.mean():.4f}  lower with twins {(v < u).sum()}/{len(u)}  P {wilcoxon(u - v).pvalue:.2g}")

P("\nComponents of the private part, 18 development datasets, 400 rows (%)")
P(f"{'learner':8s} {'single rows':>12s} {'pairs, triples':>15s} {'four or more':>13s} {'seed':>6s} {'R2 of the law':>14s} {'R2, held-out fractions':>23s}")
for q, v in K["learners"].items():
    P(f"{q:8s} {100 * v['additive']:12.1f} {100 * v['low']:15.1f} {100 * v['high']:13.1f} {100 * v['seed']:6.1f} {v['r2']:14.4f} {v['held_out']['r2']:23.3f}")
P("Private part at 283 rows, mean absolute log error: " + ", ".join(f"{k} {v:.3f}" for k, v in K["recovery_mean_abs"].items()))

P("\nVariants of Twins, change of the error (%)")
for m, v in E["ablation"].items():
    P(f"{m:28s} forecast error {v['forecast_error']['change']:+6.1f}  improvement error {v['improvement_error']['change']:+6.1f}  correct decisions {100 * v['decisions']:.1f}")
P("\nForecast error by learner: Twins, total-error law, boosting on development data")
for q, v in M["learner"].items():
    P(f"{q:8s} {v['twins']:.3f} {v['total_error_law']:.3f} {v['strongest_competitor']:.3f}  P (total-error law) {v['p']:.2g}  Twins better {v['wins']}/{v['datasets']}")
P("\nCoverage of the forecast intervals (%)")
P("  ".join(f"{100 * a:.0f}: {100 * b:.1f}" for a, b in zip(M["coverage"]["nominal"], M["coverage"]["dataset_mean"])))
P("\nDecisions on an increase from 500 to 4,000 rows")
for m, v in sorted(E["decisions"]["methods"].items(), key=lambda t: -t[1]["mean"]):
    P(f"{m:42s} correct {100 * v['mean']:5.1f}  difference in reduction {v['mae']:.3f}")
P("\nNumber of rows needed for a required reduction, share of forecasts within a factor of 2")
for m, v in sorted(D["rows_needed"].items(), key=lambda t: -t[1]["within_factor_2"]):
    P(f"{m:28s} {100 * v['within_factor_2']:5.1f}  not reached {100 * v['not_reached']:5.1f}")
P("\nImage networks: forecast error, improvement error")
for m, v in sorted(Q["images"]["methods"].items(), key=lambda t: t[1]["mean"]):
    P(f"{m:34s} {v['mean']:.3f} {v['improvement_error']:.3f}")
for m, v in J("image_hyperparameters").items():
    if "from images" in m:
        P(f"{m:34s} {v['forecast_error']:.3f} {v['improvement_error']:.3f}")
P("\nForecast error for other sample sizes")
for n, d in Q["size"].items():
    P(f"{n:>5s} rows: " + "  ".join(f"{m} {v['mean']:.3f}" for m, v in sorted(d.items(), key=lambda t: t[1]["mean"])))
open(f"{HERE}/tables.txt", "w").write("\n".join(out) + "\n")
print(f"tables.txt: {len(out)} lines")

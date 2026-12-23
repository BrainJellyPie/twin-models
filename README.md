# Twins

Code for a method that forecasts how much the error of a learning algorithm decreases with more training data.

Twins separates the error of an algorithm into a shared part C and a private part V with pairs of models trained on separate rows. Each part is extended with its own law, and the average of K models trained on separate rows has the forecast error C + V / K. The code calls a learning algorithm a learner.

The repository contains the code alone. The scripts download the public datasets and write all measurements, results, tables and figures.

## Contents

| File | Content |
|---|---|
| `twinlib/forecast.py` | Twins and the total-error law |
| `twinlib/measure.py`, `twinlib/twins.py` | training sets inside a sample, measured parts, kinship correction |
| `twinlib/learners.py`, `twinlib/data.py` | seven learners, 79 OpenML datasets and their preparation |
| `twinlib/curves.py`, `twinlib/learned.py` | competing methods |
| `run_measure.py`, `run_kinship.py`, `run_images.py`, `run_sample_preparation.py` | training of the models |
| `tune_hyperparameters.py`, `tune_wider_ranges.py`, `tune_images.py` | choice of the hyperparameters |
| `run_all_twins_experiments.py`, `cross_fit.py` | evaluation on the 23 test datasets and on all 79 datasets with five folds |
| `analyze_*.py` | analyses for the figures and tables |
| `make_tables.py`, `fig_method.py`, `plot_from_npy.py`, `figstyle.py` | tables and figures |
| `test_identities.py` | numerical tests of the identities and of the kinship law |

Method names in parentheses are variants of Twins and gradient boosting with the two measured parts. `krr`, `rf`, `gbdt`, `knn` and `mlp` stand for kernel regression, random forest, gradient boosting, nearest neighbors and the neural network. `E`, `C` and `V` are the total error and its two parts inside the sample, `tE` and `tC` are the test error and its shared part, and `t4` is the test error of the average of four models.

## Choice of the hyperparameters

All searches use differential evolution (`scipy.optimize.differential_evolution`) and minimize the sum of the forecast error and the improvement error, averaged over datasets, on two samples of each dataset.

| Hyperparameters | Generations | Population members per hyperparameter | Random starts |
|---|---|---|---|
| 56 development datasets (`tune_hyperparameters.py`) | 30 | 8 | 3, lowest error used |
| Five folds and image networks (`cross_fit.py`, `tune_images.py`) | 22 | 6 | 1 |
| Wider ranges (`tune_wider_ranges.py`) | 40 | 8 | 2, lowest error used |

## Use

Installation and numerical tests of the identities:

```bash
pip install -r requirements.txt
python test_identities.py
```

All measurements and analyses, in order:

```bash
export TWINS_DATA=data_cache          # folder for the downloaded datasets
export LCDB_DIR=lcdb                  # folder with database-accuracy.csv from the package lcdb 0.1.0
python run_measure.py development1 100  500 5 raw/raw_development1_500
python run_measure.py development2 2026 500 5 raw/raw_development2_500
python run_measure.py test         777  500 3 raw/raw_test_500
python tune_hyperparameters.py raw results/hyperparameters.json
python run_all_twins_experiments.py raw
python tune_wider_ranges.py
python cross_fit.py raw
python run_kinship.py raw/raw_kin && python analyze_kinship.py raw
python run_images.py 11 2000 3 raw/raw_img_2000
for N in 125 250 1000 2000; do MAXMULT=16 python run_measure.py development2 2026 $N 2 raw/raw_size_$N 44979,44146,44068,44069,1461,45022,44129,44128; done
python analyze_forecasts.py raw && python tune_images.py raw
python analyze_supplementary.py raw && python analyze_composition.py raw && python analyze_sensitivity.py raw
python run_sample_preparation.py raw/raw_sample_preparation && python analyze_sample_preparation.py raw
python make_tables.py
python fig_method.py && python plot_from_npy.py
```

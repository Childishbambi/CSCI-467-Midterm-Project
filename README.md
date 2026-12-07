# Predicting Formula 1 Race Outcomes from Pre-Race Data

CSCI 467 final project by Ada Basar, Allyson Thai Le and Anushka Vastawat.

## Data

Raw dataset: https://github.com/muharsyad/formula-one-datasets

The feature files used in the report are already in this repository. To rebuild them:

```bash
python3 build_f1_feature_dataset.py /path/to/formula-one-datasets-main
python3 validate_f1_features.py
```


## Setup

```bash
pip install pandas scikit-learn lightgbm matplotlib
```

## Reproduce the results

Train on 2006 to 2017, tune on 2018:

```bash
python3 baseline_qualifying.py
python3 train_logistic_regression.py
python3 train_random_forest_extra_trees.py
python3 plot_features.py
python3 train_ranker.py
```

Final evaluation on the 2019 to 2020 test set:

```bash
python3 baseline_qualifying.py --include-test
python3 train_logistic_regression.py --include-test
python3 train_random_forest_extra_trees.py --include-test
python3 train_ranker.py --include-test
```

## Outputs

| Folder | Contents |
| --- | --- |
| `baseline_results/` | Qualifying-position baseline metrics and confusion matrices |
| `logistic_regression_results/` | Tuning results, coefficients, metrics and confusion matrices |
| `tree_models_results/` | Random Forest and Extra Trees tuning results, feature importances, plots, metrics, confusion matrices and dev predictions |
| `ranker_results/` | LightGBM ranker tuning results, qualifying-only ablation, feature importances, metrics, confusion matrices and dev predictions |

All models are scored with `evaluate.py`.

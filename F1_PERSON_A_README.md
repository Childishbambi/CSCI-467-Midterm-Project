# CSCI 467 F1 Final Report: Data and Features

## Raw dataset

Download or clone the public dataset from:

https://github.com/muharsyad/formula-one-datasets

## Run the pipeline

From the repository root, pass the path to the downloaded dataset folder:

```bash
python3 build_f1_feature_dataset.py /path/to/formula-one-datasets-main
```

This writes the full dataset, chronological train/dev/test files, and
`split_class_counts.csv` to the repository root, where the modeling scripts
expect to find them.

## Current chronological split

- Train: 2006-2017
- Development: 2018
- Test: 2019-2020

Confirm these boundaries with the group before finalizing experiments. If the
group changes them, edit the constants at the top of the script and rerun it.

## Target

- `podium`: classified P1-P3
- `top_ten`: classified P4-P10
- `outside_top_ten`: P11+, retirement, disqualification, withdrawal, or other
  unclassified result

## Important pre-race features

- `qualifying_position`, `q1_seconds`, `q2_seconds`, `q3_seconds`
- `grid`: official starting-grid position after penalties
- `driver_points_before_race`
- `constructor_points_before_race`
- Driver rolling five-race finish, points, top-ten, podium, and DNF statistics
- Constructor rolling five-race finish, points, top-ten, podium, and DNF statistics
- Driver and constructor circuit-history statistics
- Historical circuit DNF rate, calculated from prior races at that circuit
- Grid-position change and a grid-penalty indicator
- `race_group_id`, which groups all drivers in the same race for ranking models
- Driver experience and age
- Circuit ID, location, country, latitude, and longitude

## Leakage protection

Every rolling or cumulative feature is shifted by one race. Current-race
`position`, `positionText`, `points`, and `status` are retained only for the
target and error analysis; teammates must not include them in model inputs.
The circuit DNF feature is first aggregated to one row per race and then shifted,
so no driver can see any result from the race being predicted.

## Validate the generated files

After rebuilding, run:

```bash
python3 validate_f1_features.py
```

The validator checks the expected split sizes and class counts, duplicate rows,
race grouping, new feature columns, and within-race consistency of the circuit
DNF history.

## Missing values

Historical features are naturally missing for rookie drivers, new teams, and
drivers or teams visiting a circuit for the first time. Modeling pipelines
should impute numeric missing values using training-set medians and optionally
add missing-value indicators. Do not calculate imputation values using the
development or test sets.

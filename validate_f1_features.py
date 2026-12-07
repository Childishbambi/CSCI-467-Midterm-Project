"""Validate the final F1 feature files after rebuilding them."""

from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent
FILES = {
    "train": "f1_features_train_2006_2017.csv",
    "dev": "f1_features_dev_2018.csv",
    "test": "f1_features_test_2019_2020.csv",
}
EXPECTED = {
    "train": {"rows": 4904, "races": 226, "podium": 678, "top_ten": 1573,
              "outside_top_ten": 2653},
    "dev": {"rows": 420, "races": 21, "podium": 63, "top_ten": 147,
            "outside_top_ten": 210},
    "test": {"rows": 758, "races": 38, "podium": 114, "top_ten": 265,
             "outside_top_ten": 379},
}
NEW_COLUMNS = {
    "driver_recent_dnf_rate",
    "constructor_recent_dnf_rate",
    "circuit_dnf_rate_before",
    "grid_position_change",
    "grid_penalty_flag",
    "race_group_id",
}


def validate_split(name: str, data: pd.DataFrame) -> None:
    expected = EXPECTED[name]
    assert len(data) == expected["rows"], (name, "rows", len(data))
    assert data[["season", "round"]].drop_duplicates().shape[0] == expected["races"]
    assert data.duplicated(["season", "round", "driverId"]).sum() == 0
    assert NEW_COLUMNS.issubset(data.columns)

    counts = data["target_class"].value_counts()
    for label in ["podium", "top_ten", "outside_top_ten"]:
        assert counts.get(label, 0) == expected[label], (name, label, counts.to_dict())

    expected_group = data["season"].astype(str) + "_" + data["round"].astype(str)
    assert data["race_group_id"].astype(str).equals(expected_group)
    assert data["grid_penalty_flag"].isin([0, 1]).all()

    # One historical circuit value must be shared by every driver in a race.
    per_race_values = data.groupby(["season", "round"])[
        "circuit_dnf_rate_before"
    ].nunique(dropna=False)
    assert per_race_values.le(1).all()


def main() -> None:
    for name, filename in FILES.items():
        validate_split(name, pd.read_csv(DATA_DIR / filename))
    print("All F1 feature files passed validation.")


if __name__ == "__main__":
    main()

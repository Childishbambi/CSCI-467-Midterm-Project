import argparse
from itertools import product
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from evaluate import CLASSES, evaluate, format_report, metrics_row
from train_logistic_regression import NUMERIC_FEATURES, RACE, load_split

OUTPUT_DIR = Path(__file__).resolve().parent / "ranker_results"
QUALIFYING_FEATURES = ["qualifying_position", "grid_position", "q1_gap_pct", "q2_gap_pct", "q3_gap_pct"]
FEATURE_SETS = {"all": NUMERIC_FEATURES + ["circuitId"], "qualifying_only": QUALIFYING_FEATURES}
CONTEXT_COLUMNS = ["season", "round", "raceName", "driverName", "constructorName", "qualifying_position", "grid", "status", "positionText"]
GRID = {
    "label": ["class", "position"],
    "n_estimators": [50, 100, 300],
    "learning_rate": [0.01, 0.03, 0.1],
    "num_leaves": [3, 7, 15, 31],
    "min_child_samples": [10, 40],
}


def relevance(data, label):
    if label == "class":
        return data["target_class"].map({"podium": 2, "top_ten": 1, "outside_top_ten": 0})
    position = pd.to_numeric(data["positionText"], errors="coerce")
    return (21 - position).clip(lower=0).fillna(0).astype(int)


def prepare(data):
    data = data.sort_values(RACE + ["qualifying_position"]).reset_index(drop=True)
    data["circuitId"] = data["circuitId"].astype("category")
    return data


def to_classes(data, scores):
    rank = data.assign(score=scores).groupby(RACE)["score"].rank(ascending=False, method="first")
    return pd.cut(rank, [0, 3, 10, float("inf")], labels=CLASSES).astype(str)


def fit(train, features, params):
    params = dict(params)
    label = params.pop("label")
    model = lgb.LGBMRanker(objective="lambdarank", random_state=467, verbose=-1, **params)
    groups = train.groupby(RACE, sort=False).size().to_numpy()
    return model.fit(train[features], relevance(train, label), group=groups)


def tune(train, dev, features):
    rows, best = [], (None, -1.0, None)
    for values in product(*GRID.values()):
        params = dict(zip(GRID, values))
        model = fit(train, features, params)
        scores = {
            split: evaluate(data["target_class"], to_classes(data, model.predict(data[features])))["macro_f1"]
            for split, data in [("train", train), ("dev", dev)]
        }
        rows.append({**params, "train_macro_f1": scores["train"], "dev_macro_f1": scores["dev"]})
        if scores["dev"] > best[1]:
            best = (model, scores["dev"], params)
    return best[0], best[2], pd.DataFrame(rows).sort_values("dev_macro_f1", ascending=False)


def main(include_test):
    splits = {"train": load_split("train"), "dev": load_split("dev")}
    if include_test:
        splits["test"] = load_split("test")
    categories = splits["train"]["circuitId"].unique()
    for name, data in splits.items():
        data = prepare(data)
        data["circuitId"] = data["circuitId"].cat.set_categories(categories)
        splits[name] = data
    OUTPUT_DIR.mkdir(exist_ok=True)

    rows, ablation = [], []
    for set_name, features in FEATURE_SETS.items():
        model, params, tuning = tune(splits["train"], splits["dev"], features)
        tuning.to_csv(OUTPUT_DIR / f"tuning_results_{set_name}.csv", index=False)
        print(f"[{set_name}] selected {params}")
        print(tuning.head(10).round(4).to_string(index=False), end="\n\n")
        model_name = "ranker" if set_name == "all" else f"ranker_{set_name}"
        for split, data in splits.items():
            predicted = to_classes(data, model.predict(data[features]))
            results = evaluate(data["target_class"], predicted)
            print(format_report(f"{model_name} {split}", results), end="\n\n")
            rows.append(metrics_row(model_name, split, results))
            ablation.append({"features": set_name, "split": split, "accuracy": results["accuracy"], "macro_f1": results["macro_f1"]})
            if set_name == "all":
                pd.DataFrame(results["confusion_matrix"], index=CLASSES, columns=CLASSES).to_csv(
                    OUTPUT_DIR / f"confusion_matrix_{split}.csv", index_label="true_class"
                )
                if split == "dev":
                    data[CONTEXT_COLUMNS].assign(true_class=data["target_class"], predicted_class=predicted).to_csv(
                        OUTPUT_DIR / "predictions_dev.csv", index=False
                    )
        if set_name == "all":
            pd.DataFrame({"feature": features, "importance": model.booster_.feature_importance("gain")}).sort_values(
                "importance", ascending=False
            ).to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    pd.DataFrame(ablation).to_csv(OUTPUT_DIR / "ablation.csv", index=False)
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-test", action="store_true")
    main(parser.parse_args().include_test)

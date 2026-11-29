"""Train the S6E11 LightGBM baseline from the three official CSV files."""

import json
import platform
from importlib.metadata import version
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw"
OUTPUT = ROOT / "outputs" / "lightgbm_baseline"
TARGET = "is_fraud"
SPLIT = dict(n_splits=5, shuffle=True, random_state=42)
PARAMS = dict(
    objective="binary", metric="auc", n_estimators=2000, learning_rate=0.05,
    num_leaves=31, min_child_samples=50, random_state=42, deterministic=True,
    force_col_wise=True, n_jobs=4, verbosity=-1,
)
PATIENCE = 100


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_probabilities(values):
    return np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()


def write_csv(frame, name):
    path = OUTPUT / name
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def load_data():
    frames = []
    for name, expected_rows in (
        ("train", 699960), ("test", 299984), ("sample_submission", 299984)
    ):
        frame = pd.read_csv(DATA / f"{name}.csv", float_precision="round_trip")
        print(f"{name}: {len(frame):,} rows, {len(frame.columns)} columns; {frame.columns.tolist()}")
        require(len(frame) == expected_rows, f"Unexpected row count for {name}")
        require("id" in frame and frame.id.notna().all() and frame.id.is_unique,
                f"Missing or duplicate ID in {name}")
        frames.append(frame)
    train, test, template = frames
    require(template.columns.tolist() == ["id", TARGET], "Unexpected template schema")
    require(template.id.isin(test.id).all(), "Template and test IDs differ")
    require(not train.id.isin(test.id).any(), "Train and test IDs overlap")
    require(TARGET in train and TARGET not in test, "Unexpected target schema")
    require(set(train[TARGET].unique()) == {0, 1}, "Expected exactly two binary labels")
    y = train[TARGET].astype("int8")
    print(f"Target counts: {y.value_counts().sort_index().to_dict()}; positive rate: {y.mean():.10%}")
    features = [c for c in train if c in test and c != "id"]
    train_only = sorted(set(train) - set(test) - {TARGET})
    test_only = sorted(set(test) - set(train))
    print(f"Features ({len(features)}, expected 24): {features}")
    if train_only or test_only or len(features) != 24:
        print(f"Schema difference: train-only={train_only}, test-only={test_only}; using shared predictors")
    x, x_test = train[features].copy(), test[features].copy()
    categories = [
        c for c in features
        if c == "day_of_week" or pd.api.types.is_string_dtype(x[c].dtype)
    ]
    unknown_counts = {}
    for c in categories:
        levels = sorted(x[c].dropna().unique().tolist())
        unknown = x_test[c].notna() & ~x_test[c].isin(levels)
        unknown_counts[c] = int(unknown.sum())
        dtype = pd.CategoricalDtype(levels, ordered=False)
        x[c] = x[c].astype(dtype)
        x_test[c] = x_test[c].astype(dtype)
    print(f"Categorical features: {categories}; unknown test values mapped to missing: {unknown_counts}")
    return train, test, template, y, x, x_test, categories, unknown_counts


def main():
    train, test, template, y, x, x_test, categories, unknown_counts = load_data()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    splits = list(StratifiedKFold(**SPLIT).split(x, y))
    folds = np.zeros(len(train), dtype=np.int8)
    for fold, (fit_rows, valid_rows) in enumerate(splits, start=1):
        require(not np.intersect1d(fit_rows, valid_rows).size, f"Fold {fold} overlaps")
        require(not folds[valid_rows].any(), f"Repeated validation rows in fold {fold}")
        folds[valid_rows] = fold
    require((folds > 0).all(), "Some rows have no validation fold")
    fold_map = pd.DataFrame({"id": train.id, "fold": folds})
    write_csv(fold_map, "folds.csv")

    oof = np.full(len(train), np.nan)
    test_sum = np.zeros(len(test))
    scores = []
    for fold, (fit_rows, valid_rows) in enumerate(splits, start=1):
        print(f"Fold {fold}: train={len(fit_rows):,}, validation={len(valid_rows):,}")
        model = lgb.LGBMClassifier(**PARAMS)
        model.fit(
            x.iloc[fit_rows], y.iloc[fit_rows],
            eval_set=[(x.iloc[valid_rows], y.iloc[valid_rows])],
            eval_names=["validation"], eval_metric="auc",
            categorical_feature=categories,
            callbacks=[lgb.early_stopping(PATIENCE, first_metric_only=True), lgb.log_evaluation(100)],
        )
        best = model.best_iteration_
        require(best > 0 and list(model.classes_) == [0, 1], "Unexpected fitted model")
        oof[valid_rows] = model.predict_proba(x.iloc[valid_rows], num_iteration=best)[:, 1]
        test_prediction = model.predict_proba(x_test, num_iteration=best)[:, 1]
        require(valid_probabilities(test_prediction), f"Invalid test probabilities in fold {fold}")
        test_sum += test_prediction
        auc = roc_auc_score(y.iloc[valid_rows], oof[valid_rows])
        require(np.isclose(auc, model.best_score_["validation"]["auc"], rtol=0, atol=1e-12),
                "Recomputed AUC differs from LightGBM early-stopping score")
        scores.append(dict(fold=fold, roc_auc=auc, best_iteration=best,
                           validation_rows=len(valid_rows),
                           validation_positives=int(y.iloc[valid_rows].sum())))
        print(f"Fold {fold}: AUC={auc:.9f}, best iteration={best}")

    require(valid_probabilities(oof), "OOF probabilities missing or invalid")
    alignment = pd.Series(test_sum / len(splits), index=test.id)
    submission = template.copy()
    submission[TARGET] = submission.id.map(alignment)
    require(len(submission) == len(test) and submission.id.is_unique
            and submission.id.equals(template.id)
            and valid_probabilities(submission[TARGET].to_numpy()), "Invalid submission")
    write_csv(fold_map.assign(is_fraud=y, prediction=oof), "oof.csv")
    write_csv(submission, "submission.csv")

    aucs = [row["roc_auc"] for row in scores]
    metrics = dict(folds=scores, mean_roc_auc=float(np.mean(aucs)),
                   std_roc_auc=float(np.std(aucs, ddof=0)), oof_roc_auc=roc_auc_score(y, oof))
    config = dict(
        model_params=model.get_params(), early_stopping_rounds=PATIENCE, splitter=SPLIT,
        features=x.columns.tolist(), categorical_features=categories,
        unknown_test_categories=unknown_counts, train_rows=len(train), test_rows=len(test),
        positive_count=int(y.sum()), positive_rate=float(y.mean()),
        python=platform.python_version(),
        dependencies={name: version(name) for name in
                      ("lightgbm", "pandas", "numpy", "scikit-learn", "scipy",
                       "joblib", "threadpoolctl", "tzdata", "narwhals",
                       "python-dateutil", "cloudpickle")},
    )
    for filename, payload in (("params.json", config), ("metrics.json", metrics)):
        path = OUTPUT / filename
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)
    print(json.dumps(metrics, indent=2))
    print(OUTPUT / "submission.csv")


if __name__ == "__main__":
    main()

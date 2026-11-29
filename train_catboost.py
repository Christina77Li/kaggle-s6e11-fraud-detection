"""Run the CatBoost baseline and fixed blend on the saved LightGBM folds."""

import argparse
import json
import platform
from importlib.metadata import version
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

from train_lightgbm import DATA, OUTPUT as LIGHTGBM, TARGET, require, valid_probabilities


OUTPUT = LIGHTGBM.parent / "catboost_blend"
PARAMS = dict(
    iterations=700, depth=6, learning_rate=0.06, loss_function="Logloss",
    eval_metric="AUC", early_stopping_rounds=80, use_best_model=True,
    task_type="CPU", thread_count=4, random_seed=42, allow_writing_files=False,
    verbose=100,
)
RISKS = [
    "is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
    "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]


def read_csv(path):
    return pd.read_csv(path)


def align(frame, ids, name):
    require(frame.id.notna().all() and frame.id.is_unique, f"{name}: invalid IDs")
    require(len(frame) == len(ids) and ids.isin(frame.id).all(), f"{name}: unmatched IDs")
    return frame.set_index("id").loc[ids].reset_index()


def write_csv(frame, name):
    frame.to_csv(OUTPUT / name, index=False)


def report_risks(train, y):
    rows = []
    for name in RISKS:
        flag = train[name]
        require(pd.api.types.is_bool_dtype(flag) and set(flag.unique()) == {True, False},
                f"Unexpected flag values: {name}")
        rows.append(dict(flag=name, true_count=int(flag.sum()), true_frauds=int(y[flag].sum()),
                         true_fraud_rate=y[flag].mean(), false_fraud_rate=y[~flag].mean(),
                         fraud_coverage=y[flag].sum() / y.sum()))
    table = pd.DataFrame(rows)
    write_csv(table, "risk_flags.csv")
    print(table.to_string(index=False))


def evaluate(y, prediction, fold_ids):
    require(valid_probabilities(prediction), "Invalid prediction probabilities")
    return roc_auc_score(y, prediction), [
        roc_auc_score(y[fold_ids == fold], prediction[fold_ids == fold])
        for fold in range(1, 6)
    ]


def main(risk_count=False):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((LIGHTGBM / "params.json").read_text(encoding="utf-8"))
    baseline_metrics = json.loads((LIGHTGBM / "metrics.json").read_text(encoding="utf-8"))
    train = read_csv(DATA / "train.csv")
    test = read_csv(DATA / "test.csv")
    require(train.id.is_unique and test.id.is_unique and train.id.notna().all()
            and test.id.notna().all(), "Invalid official IDs")
    features = config["features"]
    categories = config["categorical_features"]
    require(len(features) == 24 and features == [c for c in train if c in test and c != "id"]
            and len(categories) == 6, "Unexpected baseline features")
    folds = align(read_csv(LIGHTGBM / "folds.csv"), train.id, "saved folds")
    light_oof = align(read_csv(LIGHTGBM / "oof.csv"), train.id, "LightGBM OOF")
    light_test = align(read_csv(LIGHTGBM / "submission.csv"), test.id, "LightGBM test")
    y = train[TARGET].to_numpy()
    fold_ids = folds.fold.to_numpy()
    require(set(fold_ids) == set(range(1, 6)), "Expected five folds")
    require(np.array_equal(light_oof.fold, fold_ids) and np.array_equal(light_oof[TARGET], y),
            "LightGBM OOF labels or folds disagree")
    light_auc, light_folds = evaluate(y, light_oof.prediction.to_numpy(), fold_ids)
    require(np.allclose([light_auc, *light_folds],
                        [baseline_metrics["oof_roc_auc"],
                         *[f["roc_auc"] for f in baseline_metrics["folds"]]],
                        atol=1e-12, rtol=0), "LightGBM scores were not reproduced")
    require(valid_probabilities(light_test[TARGET].to_numpy()), "Invalid LightGBM test probabilities")
    print(f"LightGBM OOF reproduced: {light_auc:.12f}")
    report_risks(train, y)

    x, x_test = train[features].copy(), test[features].copy()
    for column in categories:
        x[column] = x[column].astype(str)
        x_test[column] = x_test[column].astype(str)
    for column in RISKS:
        x[column] = x[column].astype("int8")
        x_test[column] = x_test[column].astype("int8")
    if risk_count:
        for frame in (x, x_test):
            frame["risk_flag_count"] = frame[RISKS].sum(axis=1)
        features = x.columns.tolist()
    test_pool = Pool(x_test, cat_features=categories, thread_count=PARAMS["thread_count"])
    oof = np.full(len(train), np.nan)
    test_sum = np.zeros(len(test))
    fold_details = []
    config = dict(model_params=PARAMS, features=features, categorical_features=categories,
                  fold_source="outputs/lightgbm_baseline/folds.csv",
                  blend_weights={"lightgbm": 0.5, "catboost": 0.5},
                  python=platform.python_version(),
                  dependencies={name: version(name) for name in
                                ("catboost", "numpy", "pandas", "scikit-learn", "scipy")})
    (OUTPUT / "params.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for fold in range(1, 6):
        valid = fold_ids == fold
        print(f"CatBoost fold {fold}", flush=True)
        fit_pool = Pool(x.loc[~valid], y[~valid], cat_features=categories,
                        thread_count=PARAMS["thread_count"])
        valid_pool = Pool(x.loc[valid], y[valid], cat_features=categories,
                          thread_count=PARAMS["thread_count"])
        model = CatBoostClassifier(**PARAMS)
        started = perf_counter()
        model.fit(fit_pool, eval_set=valid_pool)
        fit_seconds = perf_counter() - started
        best_round = model.get_best_iteration() + 1
        require(best_round > 0 and best_round == model.tree_count_
                and model.classes_.tolist() == [0, 1], "Unexpected CatBoost fitted model")
        oof[valid] = model.predict_proba(valid_pool, ntree_end=best_round)[:, 1]
        fold_test = model.predict_proba(test_pool, ntree_end=best_round)[:, 1]
        require(valid_probabilities(fold_test), "Invalid CatBoost test predictions")
        test_sum += fold_test
        auc = roc_auc_score(y[valid], oof[valid])
        require(abs(auc - model.get_best_score()["validation"]["AUC"]) < 1e-12,
                "CatBoost validation AUC mismatch")
        fold_details.append(dict(fold=fold, best_round=best_round, fit_seconds=fit_seconds,
                                 roc_auc=auc))
        print(f"Fold {fold}: {auc:.9f}, round={best_round}, fit={fit_seconds:.2f}s", flush=True)

    test_probability = test_sum / 5
    cat_oof = folds.assign(is_fraud=y.astype("int8"), prediction=oof)
    cat_oof = align(cat_oof, light_oof.id, "CatBoost OOF")
    require(np.array_equal(cat_oof.fold, light_oof.fold)
            and np.array_equal(cat_oof[TARGET], light_oof[TARGET]), "OOF join mismatch")
    started = perf_counter()
    blend_oof = (0.5 * light_oof.prediction + 0.5 * cat_oof.prediction).to_numpy()
    blend_test = 0.5 * light_test[TARGET].to_numpy() + 0.5 * test_probability
    blend_seconds = perf_counter() - started
    require(valid_probabilities(test_probability) and valid_probabilities(blend_test),
            "Invalid output test predictions")
    write_csv(cat_oof, "catboost_oof.csv")
    write_csv(pd.DataFrame({"id": test.id, "prediction": test_probability}), "catboost_test.csv")
    write_csv(cat_oof.assign(prediction=blend_oof), "blend_oof.csv")
    write_csv(pd.DataFrame({"id": test.id, "prediction": blend_test}), "blend_test.csv")
    rows = []
    for name, prediction, fit_seconds in (
        ("LightGBM", light_oof.prediction.to_numpy(), None),
        ("CatBoost", oof, sum(row["fit_seconds"] for row in fold_details)),
        ("50/50 blend", blend_oof, 0.0),
    ):
        auc, per_fold = evaluate(y, prediction, fold_ids)
        rows.append(dict(model=name, oof_roc_auc=auc, fit_seconds=fit_seconds,
                         **{f"fold_{i}_auc": a for i, a in enumerate(per_fold, 1)},
                         **{f"fold_{i}_delta_vs_lightgbm": a - b
                            for i, (a, b) in enumerate(zip(per_fold, light_folds), 1)}))
    write_csv(pd.DataFrame(rows), "comparison.csv")
    metrics = dict(comparison=rows, catboost_folds=fold_details, blend_compute_seconds=blend_seconds,
                   lightgbm_fit_time_status="not recorded in the existing baseline",
                   lightgbm_gain_status="no fold models or gain artifacts in the existing baseline")
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=PARAMS["iterations"])
    parser.add_argument("--risk-count", action="store_true")
    args = parser.parse_args()
    if args.iterations != PARAMS["iterations"]:
        OUTPUT = OUTPUT.parent / f"catboost_{args.iterations}"
        PARAMS["iterations"] = args.iterations
    if args.risk_count:
        OUTPUT = OUTPUT.with_name(OUTPUT.name + "_risk_count")
    main(risk_count=args.risk_count)

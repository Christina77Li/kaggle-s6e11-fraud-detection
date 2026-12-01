"""Rebuild the archived round12 C1_zone submission without running experiments."""

import argparse
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import run_round5 as shared
from run_round10 import fit_trees
from run_round11 import OLD_CAT, OLD_LGB, adjust, train_cat, zone
from train_catboost import align
from train_lightgbm import DATA, OUTPUT as BASE, ROOT, TARGET, require, valid_probabilities


ARCHIVE = BASE.parent / "s6e11_round12" / "C1_zone"
OUTPUT = BASE.parent / "reproduce_c1"


def prediction_bundle_files(light_path, cat_path):
    return [
        *(directory / name for directory in (light_path, cat_path) for name in ("oof.csv", "test_pred.csv")),
        ARCHIVE / "oof.csv",
        ARCHIVE / "submission.csv",
    ]


def full_predictions(directory, train, test, y, folds, light_path, cat_path, seeds_config):
    settings = shared.read_json(OLD_LGB / "params.json")
    seed42 = shared.read_json(light_path.parent / seeds_config["seed42_source"] / "params.json")
    settings.update({key: seeds_config[key] for key in ("model_params", "early_stopping_rounds")})
    settings.update({key: seed42[key] for key in ("inner_folds", "inner_seed", "smoothing")})
    settings["categorical_features"] = shared.read_json(BASE / "params.json")["categorical_features"]
    chosen = seeds_config["features"]
    seeds = seeds_config["seeds"]
    cat_config = shared.read_json(cat_path / "params.json")
    cat_base = shared.read_json(OLD_CAT / "params.json")
    fields = cat_config["native_frac_fields"]
    added = [f"{field}_frac_str_cat" for field in fields]
    require(cat_config["features"] == cat_base["features"] + added
            and cat_config["categorical_features"] == cat_base["categorical_features"] + added,
            "Archived CatBoost feature lists do not match the trainer")
    require(len(chosen) == 27 and len(set(seeds)) == 5 and chosen == seed42["selected"],
            "Unexpected archived LightGBM feature or seed configuration")
    raw_fields = sorted({field for field, _ in chosen} | set(fields))
    raw_train, raw_test = (
        pd.read_csv(DATA / f"{name}.csv", dtype=str, keep_default_na=False, usecols=["id", *raw_fields])
        for name in ("train", "test")
    )
    require(train.id.astype(str).equals(raw_train.id) and test.id.astype(str).equals(raw_test.id),
            "Raw string rows do not align")
    if directory is None:
        print(f"Full preflight passed: {len(chosen)} encodings, seeds {seeds}, "
              f"CatBoost seed {cat_config['model_params']['random_seed']}.")
        return None
    directory.mkdir(parents=True, exist_ok=False)
    parts = train, test, raw_train, raw_test, y, folds
    light = []
    for seed in seeds:
        name = f"lightgbm_seed_{seed}"
        values, metrics = fit_trees(name, chosen, *parts, settings, output=directory, seed=seed)
        shared.write_json(directory / name / "metrics.json", metrics)
        light.append(values)
    cat, _ = train_cat(parts, {"cat_frac_fields": fields}, output=directory, archived_config=cat_config)
    return tuple(np.mean([pred[i] for pred in light], axis=0) for i in (0, 1)), cat[:2]


def differences(generated, original, column):
    require(generated.columns.equals(original.columns), f"Unexpected columns in {column} comparison")
    require(generated.drop(columns=column).equals(original.drop(columns=column)),
            f"Row order, IDs or labels differ in {column} comparison")
    a, b = generated[column].to_numpy(), original[column].to_numpy()
    require(valid_probabilities(a) and valid_probabilities(b), "Invalid prediction scores")
    return dict(exact=bool(np.array_equal(a, b)), max_abs_difference=float(np.max(np.abs(a - b))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--from-predictions", action="store_true")
    modes.add_argument("--full", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Validate --full inputs without training or writing")
    cli = parser.parse_args()
    if cli.check_only and not cli.full:
        parser.error("--check-only requires --full")
    start = perf_counter()
    mode = "full" if cli.full else "from_predictions"
    directory = OUTPUT / mode
    config = shared.read_json(ARCHIVE / "params.json")
    light_path = ARCHIVE.parent / config["component_lightgbm"]
    cat_path = ROOT / config["component_catboost"]
    if cli.from_predictions:
        missing = [path for path in prediction_bundle_files(light_path, cat_path) if not path.is_file()]
        if missing:
            print("Download c1_predictions.zip from GitHub Releases and unzip it at the repository root.", file=sys.stderr)
            for path in missing:
                print(f"  {path.relative_to(ROOT).as_posix()}", file=sys.stderr)
            return 2
    require(cli.check_only or not directory.exists(), f"Output already exists: {directory}")
    train, test, template = (pd.read_csv(DATA / f"{name}.csv") for name in ("train", "test", "sample_submission"))
    require(len(train) == 699960 and len(test) == len(template) == 299984
            and all(frame.id.is_unique and frame.id.notna().all() for frame in (train, test, template))
            and set(test.id) == set(template.id) and template.columns.tolist() == ["id", TARGET],
            "Unexpected official CSV schema or IDs")
    require(set(train[TARGET]) == {0, 1}, "Invalid labels")
    y = train[TARGET].to_numpy(dtype=np.int8)
    folds = align(pd.read_csv(BASE / "folds.csv"), train.id, "fixed folds").fold.to_numpy()
    weights = np.asarray(config["weights_lgb_by_fold"])
    require(weights.shape == (5,) and set(folds) == set(range(1, 6))
            and valid_probabilities(weights), "Invalid archived folds or weights")
    test_weight = config["test_weight_lgb"]
    require(abs(weights.mean() - test_weight) < 1e-15
            and abs(test_weight + config["test_weight_catboost"] - 1) < 1e-15, "Invalid archived test weights")
    original_oof = pd.read_csv(ARCHIVE / "oof.csv")
    original_submission = pd.read_csv(ARCHIVE / "submission.csv")
    require(original_oof.id.equals(train.id) and np.array_equal(original_oof.fold, folds)
            and original_submission.id.equals(template.id),
            "Archived reference rows do not align")
    labels_by_id = train.set_index("id")[TARGET].astype("int64")
    original_oof[TARGET] = original_oof.id.map(labels_by_id)
    original_oof = original_oof[["id", "fold", TARGET, "prediction"]]
    if cli.full:
        result = full_predictions(None if cli.check_only else directory, train, test, y, folds,
                                  light_path, cat_path, shared.read_json(light_path / "params.json"))
        if cli.check_only:
            return
        light, cat = result
    else:
        args = train.id, test.id, y, folds
        light = shared.load_predictions(light_path, *args, labels_from_train=True)[:2]
        cat = shared.load_predictions(cat_path, *args, labels_from_train=True)[:2]
        directory.mkdir(parents=True, exist_ok=False)
    oof_weight = weights[folds - 1]
    p = adjust(oof_weight * light[0] + (1 - oof_weight) * cat[0], zone(train))
    test_zone = zone(test)
    q = adjust(test_weight * light[1] + (1 - test_weight) * cat[1], test_zone)
    scores = shared.score(y, p, folds)
    oof = pd.DataFrame(dict(id=train.id, fold=folds, is_fraud=y, prediction=p))
    test_pred = pd.DataFrame(dict(id=test.id, prediction=q))
    sub = template.assign(is_fraud=template.id.map(test_pred.set_index("id").prediction))
    for filename, frame in (("oof.csv", oof), ("test_pred.csv", test_pred), ("submission.csv", sub)):
        frame.to_csv(directory / filename, mode="x", index=False)
    saved_oof = pd.read_csv(directory / "oof.csv")
    saved_sub = pd.read_csv(directory / "submission.csv")
    require(saved_sub.columns.tolist() == ["id", TARGET] and len(saved_sub) == 299984
            and saved_sub.id.is_unique and saved_sub.id.equals(template.id)
            and valid_probabilities(saved_sub[TARGET].to_numpy())
            and set(saved_sub.nsmallest(int(test_zone.sum()), TARGET).id) == set(test.id[test_zone]),
            "Submission failed template or zone validation")
    report = dict(mode=mode, oof_auc=roc_auc_score(saved_oof[TARGET], saved_oof.prediction),
                  fold_auc=scores[1:], oof=differences(saved_oof, original_oof, "prediction"),
                  submission=differences(saved_sub, original_submission, TARGET),
                  test_zone_rows=int(test_zone.sum()), elapsed_seconds=perf_counter()-start)
    shared.write_json(directory / "params.json", config)
    shared.write_json(directory / "metrics.json", report)
    print(f"{directory / 'submission.csv'}\n{report}")


if __name__ == "__main__":
    raise SystemExit(main())

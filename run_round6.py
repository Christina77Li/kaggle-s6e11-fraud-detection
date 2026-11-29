"""Reproduce the tuned LightGBM, average five seeds, and evaluate two candidates."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

import run_round5 as shared
from train_catboost import align
from train_lightgbm import DATA, OUTPUT as FIRST, TARGET, require, valid_probabilities


OUTPUT = FIRST.parent / "s6e11_round6"


def update_history(rows=()):
    path = shared.HISTORY
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        previous = list(reader)
    match = [r for r in previous if r["round"] == "4" and r["experiment"] == "nested_weighted_blend"]
    require(len(match) == 1 and match[0]["public_lb"] == "0.94744", "Unexpected submission record")
    if "submitted 2026-11-30" not in match[0]["description"]:
        match[0]["description"] += "; submitted 2026-11-30"
    require(not any(r["round"] == "6" for r in previous), "round6 already recorded")
    temp = path.with_suffix(".round6.tmp")
    with temp.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(previous + list(rows))
    temp.replace(path)


def main():
    require(not (OUTPUT / "decision.json").exists(), "round6 already completed")
    update_history()
    shared.OUTPUT = OUTPUT
    train, test, template = (pd.read_csv(DATA / f"{name}.csv")
                             for name in ("train", "test", "sample_submission"))
    require(len(train) == 699960 and len(test) == len(template) == 299984
            and all(a.id.is_unique and a.id.notna().all() for a in (train, test, template))
            and set(test.id) == set(template.id) and template.columns.tolist() == ["id", TARGET],
            "Unexpected input CSVs")
    folds = align(pd.read_csv(FIRST / "folds.csv"), train.id, "fixed folds").fold.to_numpy()
    require(set(folds) == set(range(1, 6)) and set(train[TARGET]) == {0, 1}, "Invalid folds or labels")
    y = train[TARGET].to_numpy(dtype=np.int8)
    index = pd.read_csv(OUTPUT.parent / "index.csv").set_index("experiment")
    base, cat = [Path(index.loc[n, "normalized_dir"]) for n in ("lightgbm_tuned", "catboost_4000")]
    champion = shared.CHAMPION
    args = train.id, test.id, y, folds
    original, cat_pred, local = [shared.load_predictions(d, *args) for d in (base, cat, champion)]
    config = shared.read_json(base / "params.json")
    params = config["model_params"]
    features = config["features"]
    categories = shared.read_json(FIRST / "params.json")["categorical_features"]
    patience = config["early_stopping_rounds"]
    grid = shared.read_json(champion / "params.json")["grid"]
    require(len(features) == 24 and "risk_flag_count" not in features and len(categories) == 6,
            "Unexpected baseline predictors")
    seed = params["random_state"]
    seeds = list(dict.fromkeys([seed, 7, 123, 2024, 31415, 42]))[:5]
    require(len(seeds) == 5, "Expected five seeds")
    OUTPUT.mkdir(exist_ok=True)
    trials, seed_rows = [], []
    for value in seeds:
        name = f"lightgbm_seed_{value}"
        # random_state is the sklearn wrapper's alias for LightGBM's native seed.
        path = OUTPUT / name
        if (path / "metrics.json").exists():
            require(shared.read_json(path / "params.json")["model_params"] == params | {"random_state": value},
                    f"Saved parameters differ: {name}")
            pred = shared.load_predictions(path, *args)
            metrics = shared.read_json(path / "metrics.json")
        else:
            pred, metrics = shared.train_variant(name, (), train[features], test[features], y, folds,
                train.id, test.id, categories, params | {"random_state": value}, patience, None)
            shared.write_json(path / "metrics.json", metrics)
        if value == seed:
            note = dict(original_seed=seed, actual=pred[2][0], expected=original[2][0],
                        matched=f"{pred[2][0]:.6f}" == f"{original[2][0]:.6f}" == "0.947156")
            if not (OUTPUT / "reproduction.json").exists():
                shared.write_json(OUTPUT / "reproduction.json", note)
            require(note["matched"], f"Original seed failed six-decimal check: {note}")
            print("Original seed verified:", note, flush=True)
        trials.append(pred)
        seed_rows.append(dict(seed=value, **{
            f"fold{i}_auc": pred[2][i] for i in range(1, 6)}, **metrics))
        print(f"Seed {value}: OOF AUC={pred[2][0]:.9f}", flush=True)
    pd.DataFrame(seed_rows).to_csv(OUTPUT / "seeds.csv", index=False)
    shared.write_json(OUTPUT / "seeds.json", seed_rows)
    p, q = [np.mean([t[i] for t in trials], axis=0) for i in (0, 1)]
    average = p, q, shared.score(y, p, folds)
    blend, chosen, w, weights = shared.nested(average, cat_pred, y, folds, grid)
    a1, a2 = "lightgbm_seed_average", "lightgbm_seed_average_nested_blend"
    variants = {
        a1: (average, dict(seeds=seeds, model_params=params, early_stopping_rounds=patience,
                          features=features, categorical_features=categories, aggregation="arithmetic mean")),
        a2: (blend, dict(seeds=seeds, grid=grid, components=[a1, str(cat)], weights_lgb_by_fold=chosen,
                         weights_cat_by_fold=[1-v for v in chosen], test_weight_lgb=w, test_weight_cat=1-w,
                         selection="pooled AUC on the other four folds", tie_break="first on ascending grid")),
    }
    results, metrics, eligible = {}, {}, {}
    for n, (values, settings) in variants.items():
        metrics[n] = shared.save_predictions(OUTPUT / n, values, *args, settings, [])
        if n == a1:
            metrics[n]["fold_fit_seconds"] = np.sum([r["fold_fit_seconds"] for r in seed_rows],axis=0).tolist()
            metrics[n]["total_fit_seconds"] = sum(r["total_fit_seconds"] for r in seed_rows)
            metrics[n]["best_iteration_by_seed"] = {str(r["seed"]):r["fold_best_iteration"] for r in seed_rows}
        results[n] = shared.bootstrap(values, local, y, OUTPUT, f"{n}_vs_champion")
        if results[n]["passed"]:
            eligible[n] = (values, results[n], len(features), n == a2)
    winner, reason = shared.choose(eligible, y)
    pd.DataFrame(weights).to_csv(OUTPUT / a2 / "nested_weights.csv", index=False)
    rows = []
    for n, (values, _) in variants.items():
        res = results[n]
        row = dict(round=6, experiment=n, description=n, reference=champion.name,
                   oof_auc=values[2][0], delta_vs_champion=res["delta_auc"],
                   ci_low=res["ci_low"], ci_high=res["ci_high"], folds_improved=res["folds_improved"],
                   bootstrap_mean=res["bootstrap_mean"], passed=res["passed"], edge_pass=res["edge_pass"],
                   output_dir=(OUTPUT/n).as_posix(),submission_path="")
        for i in range(1,6):
            row[f"fold{i}_auc"] = values[2][i]
            row[f"fold{i}_delta"] = res["fold_deltas"][i-1]
        if n == winner:
            path = OUTPUT / n / "submission.csv"
            s = template.assign(is_fraud=template.id.map(pd.Series(values[1],index=test.id)))
            s.to_csv(path,index=False)
            saved = pd.read_csv(path)
            require(saved.columns.tolist()==["id",TARGET] and saved.id.equals(template.id)
                    and saved.id.is_unique and valid_probabilities(saved[TARGET].to_numpy())
                    and np.allclose(saved[TARGET],s[TARGET],atol=2e-16,rtol=0), "Invalid submission")
            row["submission_path"] = path.as_posix()
        shared.write_json(OUTPUT/n/"metrics.json",metrics[n] | dict(champion_comparison=res,selected=n==winner))
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUTPUT/"summary.csv",index=False)
    span = max(r["oof_auc"] for r in seed_rows)-min(r["oof_auc"] for r in seed_rows)
    shared.write_json(OUTPUT/"decision.json",dict(winner=winner,reason=reason,seed_auc_range=span,
        weights_lgb=chosen,test_weight_lgb=w))
    update_history(rows)
    if winner:
        row = next(r for r in rows if r["experiment"] == winner)
        path = Path("EXPERIMENT_RULES.md")
        before = path.read_bytes()
        start = before.index("### 本地冠军".encode())
        end = before.index("历史提交".encode(),start)
        body = before[start:end]
        for old, new in (("| nested_weighted_blend |", f"| {winner} |"),
                         ("| 0.947214 |", f"| {row['oof_auc']:.6f} |"),
                         ((champion/"submission.csv").as_posix(),row["submission_path"])):
            require(old.encode() in body, f"Missing champion entry: {old}")
            body = body.replace(old.encode(),new.encode(),1)
        path.write_bytes(before[:start]+body+before[end:])
    print("Decision:", winner, reason, flush=True)


if __name__ == "__main__":
    main()

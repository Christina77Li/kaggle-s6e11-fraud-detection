"""Run the fixed-fold S6E11 feature experiments from round5."""

import csv
import itertools
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from train_catboost import align
from train_lightgbm import DATA, OUTPUT as FIRST, TARGET, require, valid_probabilities


OUTPUT = FIRST.parent / "s6e11_round5"
CHAMPION = OUTPUT.parent / "s6e11_round4" / "nested_weighted_blend"
HISTORY = OUTPUT.parent / "experiments_v2.csv"
NUMERIC = (
    "amount_usd", "hours_since_last_txn", "txn_count_last_24h",
    "distance_from_home_km", "card_age_months", "customer_age", "account_balance_usd",
    "cvv_retry_count", "velocity_score", "merchant_risk_score", "prior_disputes",
)
BOOTSTRAP = dict(random_state=42, replicates=1000, stratified=True, paired=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, contents):
    path.write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")


def score(y, p, folds):
    require(valid_probabilities(p), "Invalid OOF predictions")
    return [roc_auc_score(y, p), *[
        roc_auc_score(y[folds == i], p[folds == i]) for i in range(1, 6)
    ]]


def load_predictions(path, ids, test_ids, y, folds, *, labels_from_train=False):
    oof = align(pd.read_csv(path / "oof.csv"), ids, str(path))
    test = align(pd.read_csv(path / "test_pred.csv"), test_ids, str(path))
    require(np.array_equal(oof.fold, folds) and (labels_from_train or np.array_equal(oof[TARGET], y)),
            f"Label or fold mismatch: {path}")
    p, q = oof.prediction.to_numpy(), test.prediction.to_numpy()
    scores = score(y, p, folds)
    metrics = read_json(path / "metrics.json")
    expected = [metrics["oof_auc"], *metrics["fold_auc"]]
    require([f"{a:.6f}" for a in scores] == [f"{a:.6f}" for a in expected],
            f"Could not reproduce OOF scores: {path}")
    require(valid_probabilities(q), f"Invalid test predictions: {path}")
    return p, q, scores


def bootstrap(candidate, reference, y, output, label):
    a, b = candidate[0], reference[0]
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    sizes = len(pos), len(neg)
    prepared = []
    for p in (a, b):
        order = np.argsort(p[neg], kind="stable")
        sorted_neg = p[neg][order]
        prepared.append((order, np.searchsorted(sorted_neg, p[pos], "left"),
                         np.searchsorted(sorted_neg, p[pos], "right")))
    cumulative = np.empty(sizes[1] + 1, dtype=np.int64)
    cumulative[0] = 0
    rng = np.random.RandomState(BOOTSTRAP["random_state"])
    draws = np.empty((BOOTSTRAP["replicates"], 2))
    start = perf_counter()
    for i in range(len(draws)):
        cp, cn = [np.bincount(rng.randint(n, size=n), minlength=n) for n in sizes]
        for j, (order, left, right) in enumerate(prepared):
            np.cumsum(cn[order], out=cumulative[1:])
            draws[i, j] = np.sum(cp * (cumulative[left] + cumulative[right])) / (2 * sizes[0] * sizes[1])
        if i == 0:
            w = np.empty(len(y), dtype=int)
            w[pos], w[neg] = cp, cn
            require(np.allclose(draws[i], [roc_auc_score(y, p, sample_weight=w) for p in (a, b)],
                                rtol=0, atol=1e-12), "Bootstrap implementation mismatch")
    diff = draws[:, 0] - draws[:, 1]
    low, high = np.quantile(diff, [0.025, 0.975])
    pd.DataFrame(dict(replicate=np.arange(1, len(draws)+1), candidate_auc=draws[:, 0],
                      reference_auc=draws[:, 1], delta=diff)).to_csv(
        output / f"{label}_bootstrap.csv", index=False)
    deltas = np.asarray(candidate[2]) - reference[2]
    result = dict(delta_auc=float(deltas[0]), bootstrap_mean=float(diff.mean()),
                  ci_low=float(low), ci_high=float(high), passed=bool(low > 0),
                  edge_pass=bool(0 < low < 0.00002), folds_improved=int(sum(deltas[1:] > 0)),
                  fold_deltas=deltas[1:].tolist(), bootstrap_seconds=perf_counter()-start)
    print(label, result, flush=True)
    return result


def frequencies(train, test):
    paired = pd.concat([train[list(NUMERIC)], test[list(NUMERIC)]], ignore_index=True)
    a, b = pd.DataFrame(index=train.index), pd.DataFrame(index=test.index)
    for c in NUMERIC:
        counts = paired[c].value_counts(dropna=False)
        a[f"{c}_frequency"] = train[c].map(counts).astype("int32")
        b[f"{c}_frequency"] = test[c].map(counts).astype("int32")
    return a, b


def ratios(fit, *frames):
    median = fit.groupby("merchant_category", observed=True).amount_usd.median()
    require(median.gt(0).all(), "Nonpositive merchant category median")
    for frame in frames:
        divisor = frame.merchant_category.map(median).astype("float64")
        require(divisor.notna().all(), "Merchant category with no training median")
        frame["amount_to_balance_plus_one"] = frame.amount_usd / (frame.account_balance_usd + 1)
        frame["amount_to_category_median"] = frame.amount_usd / divisor


def save_predictions(path, data, ids, test_ids, y, folds, params, details):
    p, q, scores = data
    require(valid_probabilities(q), "Invalid test predictions")
    path.mkdir(exist_ok=False)
    pd.DataFrame(dict(id=ids, fold=folds, is_fraud=y, prediction=p)).to_csv(path / "oof.csv", index=False)
    pd.DataFrame(dict(id=test_ids, prediction=q)).to_csv(path / "test_pred.csv", index=False)
    write_json(path / "params.json", params | {"bootstrap": BOOTSTRAP})
    return dict(oof_auc=scores[0], fold_auc=scores[1:],
                fold_best_iteration=[d["best_iteration"] for d in details] if details else [None]*5,
                fold_fit_seconds=[d["fit_seconds"] for d in details] if details else [None]*5,
                total_fit_seconds=sum(d["fit_seconds"] for d in details) if details else None)


def train_variant(name, groups, raw_train, raw_test, y, folds, ids, test_ids, categories, params, patience, freq):
    x = pd.concat([raw_train, freq[0]], axis=1) if "frequency" in groups else raw_train
    xt = pd.concat([raw_test, freq[1]], axis=1) if "frequency" in groups else raw_test
    p, q, details = np.full(len(y), np.nan), np.zeros(len(xt)), []
    for i in range(1, 6):
        valid = folds == i
        fit, hold, test = x.loc[~valid].copy(), x.loc[valid].copy(), xt.copy()
        if "ratios" in groups:
            ratios(fit, fit, hold, test)
        for c in categories:
            levels = sorted(fit[c].dropna().unique())
            require(hold[c].isin(levels).all() and test[c].isin(levels).all(), f"Unseen category: {c}")
            dtype = pd.CategoricalDtype(levels)
            for frame in (fit, hold, test):
                frame[c] = frame[c].astype(dtype)
        model = lgb.LGBMClassifier(**params)
        start = perf_counter()
        model.fit(fit, y[~valid], eval_X=hold, eval_y=y[valid], eval_metric="auc",
                  categorical_feature=categories,
                  callbacks=[lgb.early_stopping(patience, first_metric_only=True, verbose=False)])
        seconds = perf_counter()-start
        best = model.best_iteration_
        require(best > 0 and model.classes_.tolist() == [0, 1], "Invalid LightGBM fit")
        p[valid] = model.predict_proba(hold, num_iteration=best)[:, 1]
        require(abs(roc_auc_score(y[valid],p[valid])-model.best_score_["valid_0"]["auc"]) < 1e-12,
                "Validation AUC mismatch")
        test_p = model.predict_proba(test, num_iteration=best)[:, 1]
        require(valid_probabilities(test_p), f"Invalid probabilities in fold {i}")
        q += test_p / 5
        details.append(dict(fold=i, best_iteration=best, fit_seconds=seconds))
        print(name, details[-1], flush=True)
    values = p, q, score(y, p, folds)
    metrics = save_predictions(OUTPUT/name, values, ids, test_ids, y, folds,
        dict(model_params=params, early_stopping_rounds=patience, feature_groups=list(groups),
             features=fit.columns.tolist(), categorical_features=categories,
             frequency_fit_data="unlabeled train + test" if "frequency" in groups else None,
             category_median_fit_data="outer fold training rows only" if "ratios" in groups else None,
             dependencies={k:version(k) for k in ("lightgbm","numpy","pandas","scikit-learn")}), details)
    return values, metrics


def nested(light, cat, y, folds, grid):
    p, chosen, rows = np.empty(len(y)), [], []
    for i in range(1, 6):
        m = folds == i
        scores = [roc_auc_score(y[~m], w*light[0][~m]+(1-w)*cat[0][~m]) for w in grid]
        j = int(np.argmax(scores))
        w = grid[j]
        chosen.append(w)
        p[m] = w*light[0][m]+(1-w)*cat[0][m]
        rows.extend(dict(heldout_fold=i, weight_lgb=g, selection_auc=a, selected=k == j)
                    for k, (g, a) in enumerate(zip(grid, scores)))
    w = float(np.mean(chosen))
    q = w*light[1]+(1-w)*cat[1]
    return (p, q, score(y, p, folds)), chosen, w, rows


def choose(candidates, y):
    if not candidates:
        return None, "No candidate passed the paired bootstrap against the local champion."
    if len(candidates) == 1:
        return next(iter(candidates)), "Only one candidate passed."
    wins = dict.fromkeys(candidates, 0)
    for a, b in itertools.combinations(candidates, 2):
        compare = bootstrap(candidates[a][0], candidates[b][0], y, OUTPUT, f"{a}_vs_{b}")
        if compare["ci_low"] > 0:
            wins[a] += 1
        elif compare["ci_high"] < 0:
            wins[b] += 1
    for name, count in wins.items():
        if count == len(candidates)-1:
            return name, "Won all pairwise bootstrap comparisons."
    def order(name):
        _, summary, size, is_blend = candidates[name]
        return (summary["ci_low"], summary["folds_improved"], not is_blend, -size)
    return max(candidates, key=order), "Pairwise bootstrap did not identify a dominant candidate; used rule 5.4 ordering."


def append_history(rows):
    with HISTORY.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        previous = list(reader)
    require(not any(r["round"] == "5" for r in previous), "round5 already recorded")
    temp = HISTORY.with_suffix(".round5.tmp")
    with temp.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(previous + rows)
    temp.replace(HISTORY)


def main():
    require(not OUTPUT.exists(), "round5 directory already exists")
    train, test, template = (pd.read_csv(DATA/f"{name}.csv")
                             for name in ("train","test","sample_submission"))
    require(train.id.is_unique and test.id.is_unique and template.id.is_unique
            and len(train)==699960 and len(test)==len(template)==299984
            and set(test.id)==set(template.id) and template.columns.tolist()==["id",TARGET],
            "Unexpected official CSV schema or IDs")
    folds = align(pd.read_csv(FIRST/"folds.csv"), train.id, "fixed folds").fold.to_numpy()
    require(set(folds) == set(range(1,6)) and set(train[TARGET]) == {0,1}, "Unexpected folds or labels")
    y = train[TARGET].to_numpy(dtype=np.int8)
    index = pd.read_csv(OUTPUT.parent/"index.csv").set_index("experiment")
    baseline = Path(index.loc["lightgbm_tuned","normalized_dir"])
    cat = Path(index.loc["catboost_4000","normalized_dir"])
    base, local, cat_values = [load_predictions(d,train.id,test.id,y,folds)
                               for d in (baseline,CHAMPION,cat)]
    settings = read_json(baseline/"params.json")
    features, params = settings["features"], settings["model_params"]
    patience = settings["early_stopping_rounds"]
    categories = read_json(FIRST/"params.json")["categorical_features"]
    require(len(features)==24 and "risk_flag_count" not in features and len(categories)==6,
            "Unexpected base features")
    grid = read_json(CHAMPION/"params.json")["grid"]
    x, xt = train[features].copy(), test[features].copy()
    for col in features:
        if pd.api.types.is_bool_dtype(x[col]):
            x[col], xt[col] = x[col].astype("int8"), xt[col].astype("int8")
    freq = frequencies(x, xt)
    OUTPUT.mkdir()
    variants, rows, candidates, effective = {}, [], {}, []
    groups = [("frequency",),("ratios",)]
    for label, added in zip(("frequency","ratios","frequency_and_ratios"),groups):
        values, metrics = train_variant(label, added, x, xt, y, folds, train.id, test.id,
                                        categories, params, patience, freq)
        feature_result = bootstrap(values, base, y, OUTPUT, f"{label}_vs_tuned")
        if feature_result["passed"] and len(added) == 1:
            effective.extend(added)
        if label == "ratios" and len(effective) == 2:
            groups.append(tuple(effective))
        result = bootstrap(values, local, y, OUTPUT, f"{label}_vs_champion")
        variants[label] = (values, metrics | dict(feature_comparison=feature_result), result)
        if feature_result["passed"] and result["passed"]:
            candidates[label] = (values, result, 24+11*("frequency" in added)+2*("ratios" in added), False)
        print(f"{label} OOF AUC {values[2][0]:.9f}, effective={feature_result['passed']}", flush=True)
    for label, (light, metrics, _) in list(variants.items()):
        if not metrics["feature_comparison"]["passed"]:
            continue
        name = f"{label}_nested_blend"
        values, chosen, w, weights = nested(light, cat_values, y, folds, grid)
        metrics = save_predictions(OUTPUT/name, values, train.id, test.id, y, folds,
            dict(components=[label,str(cat)],grid=grid,weights_lgb_by_fold=chosen,
                 weights_cat_by_fold=[1-v for v in chosen],test_weight_lgb=w,test_weight_cat=1-w,
                 tie_break="first on ascending grid",objective="pooled AUC on other four folds"), [])
        pd.DataFrame(weights).to_csv(OUTPUT/name/"nested_weights.csv", index=False)
        result = bootstrap(values, local, y, OUTPUT, f"{name}_vs_champion")
        variants[name] = (values, metrics, result)
        if result["passed"]:
            candidates[name] = (values, result, len(read_json(OUTPUT/label/"params.json")["features"]), True)
    winner, reason = choose(candidates, y)
    for name, (values, metrics, result) in variants.items():
        f = metrics.get("feature_comparison") or {}
        write_json(OUTPUT/name/"metrics.json", metrics | dict(champion_comparison=result, selected=name==winner))
        row = dict(round=5,experiment=name,description=name,reference=CHAMPION.name,
                   oof_auc=values[2][0],delta_vs_champion=result["delta_auc"],ci_low=result["ci_low"],
                   ci_high=result["ci_high"],bootstrap_mean=result["bootstrap_mean"],
                   folds_improved=result["folds_improved"],passed=result["passed"],
                   edge_pass=result["edge_pass"],feature_effective=f.get("passed"),
                   feature_delta=f.get("delta_auc"),feature_ci_low=f.get("ci_low"),feature_ci_high=f.get("ci_high"),
                   feature_folds_improved=f.get("folds_improved"),feature_bootstrap_mean=f.get("bootstrap_mean"),
                   selected=name==winner,output_dir=(OUTPUT/name).as_posix(), submission_path="")
        for i in range(1,6):
            row[f"fold{i}_auc"] = values[2][i]
            row[f"fold{i}_delta"] = result["fold_deltas"][i-1]
            row[f"fold{i}_feature_delta"] = f["fold_deltas"][i-1] if f else None
        if name == winner:
            path = OUTPUT/name/"submission.csv"
            prediction = pd.Series(values[1],index=test.id)
            s = template.assign(is_fraud=template.id.map(prediction))
            s.to_csv(path,index=False)
            checked = pd.read_csv(path)
            require(checked.columns.tolist()==["id",TARGET] and checked.id.equals(template.id)
                    and checked.id.is_unique and valid_probabilities(checked[TARGET].to_numpy())
                    and np.allclose(checked[TARGET],s[TARGET],atol=2e-16,rtol=0), "Invalid submission")
            row["submission_path"] = path.as_posix()
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUTPUT/"summary.csv",index=False)
    append_history(rows)
    write_json(OUTPUT/"decision.json", dict(winner=winner, reason=reason, effective_groups=effective,
        combination_run=len(effective)==2, local_champion_at_start=CHAMPION.as_posix(),
        single_model_gate="positive lower CI versus both tuned baseline and local champion"))
    print("Decision:", winner, reason, flush=True)


if __name__ == "__main__":
    main()

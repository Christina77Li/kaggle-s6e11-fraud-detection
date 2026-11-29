"""Search LightGBM, then evaluate the predefined S6E11 follow-up experiments."""

import argparse
import ctypes
import json
import subprocess
import sys
from time import perf_counter

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from train_catboost import RISKS, align, evaluate
from train_lightgbm import DATA, OUTPUT as BASE, PARAMS, TARGET, load_data, require, valid_probabilities


OUT = BASE.parent / "s6e11_followup"
SCORES = OUT / "experiments.csv"
CB = BASE.parent / "catboost_4000"
CB_RISK = CB.with_name("catboost_4000_risk_count")
FIXED = {**PARAMS, "learning_rate": 0.02, "n_estimators": 4000, "subsample_freq": 1}
SEARCH = dict(num_leaves=[16, 128], min_child_samples=[20, 256],
              feature_fraction=[0.6, 1.0], bagging_fraction=[0.6, 1.0],
              lambda_l1=[1e-8, 10.0], lambda_l2=[1e-8, 10.0])


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record(name, overall, folds, reference, status="未提交", eligible=False):
    previous = pd.read_csv(SCORES, keep_default_na=False) if SCORES.exists() else pd.DataFrame()
    old = previous[previous.experiment == name] if not previous.empty else previous
    if not old.empty:
        status = old.iloc[0].submitted
    row = dict(experiment=name, oof_auc=overall, reference=reference[0],
               delta_oof=overall-reference[1], eligible=eligible, submitted=status,
               public_lb=old.iloc[0].public_lb if not old.empty else "")
    for i, (score, ref) in enumerate(zip(folds, reference[2]), 1):
        row[f"fold_{i}_auc"] = score
        row[f"fold_{i}_delta"] = score-ref
    if not previous.empty:
        previous = previous[previous.experiment != name]
    temp = SCORES.with_suffix(".tmp")
    pd.concat([previous, pd.DataFrame([row])], ignore_index=True).to_csv(temp, index=False)
    temp.replace(SCORES)


def lgb_fit(x, y, categories, fit, valid, params):
    model = lgb.LGBMClassifier(**params)
    model.fit(x.loc[fit], y[fit], eval_X=x.loc[valid], eval_y=y[valid],
              categorical_feature=categories, eval_metric="auc",
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
    return model


def search(x, y, folds, categories):
    path = OUT / "optuna"
    path.mkdir(exist_ok=True)
    save_json(path / "search_config.json", dict(
        ranges=SEARCH, fixed=FIXED, folds=[1, 2, 3], trials=30, seed=42,
        sampling="log for num_leaves, min_child_samples and both lambdas",
        early_stopping_rounds=100, optuna_version=optuna.__version__,
    ))
    study = optuna.create_study(
        storage=f"sqlite:///{(path / 'study.sqlite3').as_posix()}", study_name="lightgbm",
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42), load_if_exists=True,
    )

    def objective(trial):
        settings = {
            key: (trial.suggest_int(key, *limits, log=True) if isinstance(limits[0], int)
                  else trial.suggest_float(key, *limits, log=key.startswith("lambda")))
            for key, limits in SEARCH.items()
        }
        start = perf_counter()
        scores, rounds = [], []
        for i in (1, 2, 3):
            model = lgb_fit(x, y, categories, folds != i, folds == i, {**FIXED, **settings})
            scores.append(model.best_score_["valid_0"]["auc"])
            rounds.append(model.best_iteration_)
            print(f"Optuna trial {trial.number + 1}/30 fold {i}: {scores[-1]:.8f}, round {rounds[-1]}", flush=True)
        trial.set_user_attr("fold_auc", scores)
        trial.set_user_attr("best_rounds", rounds)
        trial.set_user_attr("seconds", perf_counter() - start)
        return float(np.mean(scores))

    done = len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)))
    if done < 30:
        study.optimize(objective, n_trials=30-done,
                       callbacks=[lambda current, _: current.trials_dataframe().to_csv(
                           path / "trials.csv", index=False)])
    save_json(path / "best.json", dict(trial=study.best_trial.number, mean_auc=study.best_value,
                                      params={**FIXED, **study.best_params}))
    return {**FIXED, **study.best_params}


def fit_five(name, x, x_test, y, folds, categories, train_ids, test_ids, params, use_xgb=False):
    path = OUT / name
    path.mkdir(exist_ok=True)
    oof, test = np.full(len(x), np.nan), np.zeros(len(x_test))
    details, gains = [], []
    for i in range(1, 6):
        valid = folds == i
        start = perf_counter()
        if use_xgb:
            model = XGBClassifier(**params)
            model.fit(x.loc[~valid], y[~valid], eval_set=[(x.loc[valid], y[valid])], verbose=False)
            best = model.best_iteration + 1
        else:
            model = lgb_fit(x, y, categories, ~valid, valid, params)
            best = model.best_iteration_
        elapsed = perf_counter() - start
        if use_xgb:
            model.save_model(path / f"fold_{i}.ubj")
        else:
            model.booster_.save_model(str(path / f"fold_{i}.txt"), num_iteration=best)
            gain = model.booster_.feature_importance(importance_type="gain", iteration=best)
            require(gain.sum() > 0, f"No split gain in fold {i}")
            gains.extend(dict(fold=i, feature=f, gain=float(g), normalized_gain=float(g/gain.sum()))
                         for f, g in zip(x.columns, gain))
        oof[valid] = model.predict_proba(x.loc[valid])[:, 1]
        test += model.predict_proba(x_test)[:, 1] / 5
        details.append(dict(fold=i, best_round=best, seconds=elapsed,
                            auc=roc_auc_score(y[valid], oof[valid])))
        print(f"{name} {details[-1]}", flush=True)
    require(valid_probabilities(test), f"Invalid test probabilities for {name}")
    overall, scores = evaluate(y, oof, folds)
    pd.DataFrame(dict(id=train_ids, fold=folds, is_fraud=y, prediction=oof)).to_csv(path / "oof.csv", index=False)
    pd.DataFrame(dict(id=test_ids, prediction=test)).to_csv(path / "test.csv", index=False)
    if gains:
        gain_frame = pd.DataFrame(gains)
        gain_frame.to_csv(path / "gain_folds.csv", index=False)
        gain_frame.groupby("feature").normalized_gain.agg(["mean", "std"]).sort_values(
            "mean", ascending=False).to_csv(path / "gain_summary.csv")
    save_json(path / "metrics.json", dict(params=params, features=x.columns.tolist(), folds=details,
                                          overall=overall, fold_auc=scores))
    return overall, scores


def blend(name, sources, train_ids, test_ids, y, folds, reference, template):
    path = OUT / name
    path.mkdir(exist_ok=True)
    oof, test = [], []
    for oof_path, test_path in sources:
        a = align(pd.read_csv(oof_path), train_ids, str(oof_path))
        b = align(pd.read_csv(test_path), test_ids, str(test_path))
        require(np.array_equal(a.fold, folds) and np.array_equal(a[TARGET], y),
                f"Labels or folds disagree in {oof_path}")
        require(valid_probabilities(a.prediction.to_numpy())
                and valid_probabilities(b.prediction.to_numpy()), "Invalid component probabilities")
        oof.append(a.prediction.to_numpy())
        test.append(b.prediction.to_numpy())
    oof, test = np.mean(oof, axis=0), np.mean(test, axis=0)
    overall, scores = evaluate(y, oof, folds)
    eligible = bool(overall-reference[1] >= 0.0005
                    and sum(a > b for a, b in zip(scores, reference[2])) >= 4)
    pd.DataFrame(dict(id=train_ids, fold=folds, is_fraud=y, prediction=oof)).to_csv(path / "oof.csv", index=False)
    pd.DataFrame(dict(id=test_ids, prediction=test)).to_csv(path / "test.csv", index=False)
    submission = template.assign(is_fraud=template.id.map(pd.Series(test, index=test_ids)))
    require(submission.id.is_unique and valid_probabilities(submission[TARGET].to_numpy()),
            "Invalid submission")
    submission.to_csv(path / "submission.csv", index=False)
    saved = pd.read_csv(path / "submission.csv")
    require(saved.columns.equals(template.columns) and saved.id.equals(template.id)
            and valid_probabilities(saved[TARGET].to_numpy())
            and np.allclose(saved[TARGET], submission[TARGET], rtol=0, atol=2e-16),
            "On-disk submission failed validation")
    record(name, overall, scores, reference, eligible=eligible)
    save_json(path / "metrics.json", dict(
        overall=overall, fold_auc=scores, eligible=eligible, reference=reference[0],
        delta_oof=overall-reference[1], fold_deltas=[a-b for a, b in zip(scores, reference[2])],
        component_count=len(sources),
    ))
    print(f"{name}: {overall:.9f}, passes CV gate={eligible}", flush=True)
    return overall, scores


def pair(path, cat=False):
    return (path / "catboost_oof.csv", path / "catboost_test.csv") if cat else (
        path / "oof.csv", path / "test.csv")


def wait_for_training():
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    for pid_file, result in (
        (CB / "pid.txt", CB / "metrics.json"),
        (OUT / "tune_pid.txt", OUT / "lightgbm_tuned" / "metrics.json"),
    ):
        if not result.exists():
            pid = int(pid_file.read_text().strip())
            print(f"Waiting for PID {pid}: {result}", flush=True)
            handle = kernel.OpenProcess(0x00100000, False, pid)
            if handle:
                try:
                    require(kernel.WaitForSingleObject(handle, 0xFFFFFFFF) == 0,
                            f"Could not wait for PID {pid}")
                finally:
                    kernel.CloseHandle(handle)
        require(result.exists(), f"Training exited before writing {result}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tune", "followup", "wait"])
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True)
    if stage == "wait":
        wait_for_training()
    train, test, template, y, x, x_test, categories, _ = load_data()
    y = y.to_numpy()
    folds = align(pd.read_csv(BASE / "folds.csv"), train.id, "folds").fold.to_numpy()
    require(set(folds) == set(range(1, 6)), "Expected five fixed folds")
    args = train.id, test.id, y, folds
    old = load_json(BASE.parent / "catboost_blend" / "metrics.json")["comparison"]
    reference = ("blend_700", old[2]["oof_roc_auc"], [old[2][f"fold_{i}_auc"] for i in range(1, 6)])
    for name, metric in zip(("lightgbm_baseline", "catboost_700", "blend_700"), old):
        record(name, metric["oof_roc_auc"], [metric[f"fold_{i}_auc"] for i in range(1, 6)],
               reference, status="未核实")
    tuned = OUT / "lightgbm_tuned"
    if stage == "tune":
        params = search(x, y, folds, categories)
        score, per_fold = fit_five("lightgbm_tuned", x, x_test, y, folds, categories, train.id, test.id, params)
        record("lightgbm_tuned", score, per_fold, reference)
        return

    params = load_json(OUT / "optuna" / "best.json")["params"]
    cb = load_json(CB / "metrics.json")
    for name, metric in zip(("catboost_4000", "blend_4000_original_lgbm"), cb["comparison"][1:]):
        record(name, metric["oof_roc_auc"], [metric[f"fold_{i}_auc"] for i in range(1, 6)], reference)
    incumbent = reference
    tuned_result = blend("tuned_blend", [pair(tuned), pair(CB, cat=True)], *args, incumbent, template)
    if load_json(OUT / "tuned_blend" / "metrics.json")["eligible"]:
        incumbent = ("tuned_blend", *tuned_result)
    for frame in (x, x_test):
        frame["risk_flag_count"] = frame[RISKS].sum(axis=1)
    risk_lgb = OUT / "lightgbm_risk_count"
    if not (CB_RISK / "metrics.json").exists():
        with (OUT / "catboost_risk_count.log").open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [sys.executable, "-u", "train_catboost.py", "--iterations", "4000", "--risk-count"],
                cwd=DATA.parents[1], stdout=log, stderr=subprocess.STDOUT,
            )
            try:
                results = fit_five("lightgbm_risk_count", x, x_test, y, folds, categories,
                                   train.id, test.id, params)
            finally:
                code = proc.wait()
            require(code == 0, "CatBoost risk count failed, see log")
    else:
        results = fit_five("lightgbm_risk_count", x, x_test, y, folds, categories,
                           train.id, test.id, params)
    record("lightgbm_risk_count", *results, reference)
    cb_risk = load_json(CB_RISK / "metrics.json")["comparison"][1]
    record("catboost_risk_count", cb_risk["oof_roc_auc"],
           [cb_risk[f"fold_{i}_auc"] for i in range(1, 6)], reference)
    risk_result = blend("risk_count_blend", [pair(risk_lgb), pair(CB_RISK, cat=True)], *args, incumbent, template)
    if load_json(OUT / "risk_count_blend" / "metrics.json")["eligible"]:
        incumbent = ("risk_count_blend", *risk_result)
    xgb_params = dict(n_estimators=2500, learning_rate=0.04, max_depth=6,
                      min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                      tree_method="hist", enable_categorical=True, eval_metric="auc",
                      early_stopping_rounds=100, random_state=42, n_jobs=4)
    result = fit_five("xgboost_risk_count", x, x_test, y, folds, categories, train.id, test.id,
                      xgb_params, use_xgb=True)
    record("xgboost_risk_count", *result, reference)
    blend("three_model_blend", [pair(risk_lgb), pair(CB_RISK, cat=True),
                               pair(OUT / "xgboost_risk_count")], *args, incumbent, template)
    experiments = pd.read_csv(SCORES)
    best = experiments.loc[experiments.oof_auc.idxmax()]
    save_json(OUT / "best_by_cv.json", dict(experiment=best.experiment, oof_auc=float(best.oof_auc)))


if __name__ == "__main__":
    main()

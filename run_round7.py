"""Verify the archived A2 blend and diagnose train/test distribution shift."""

import csv
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from run_round5 import load_predictions, read_json, score, write_json
from train_catboost import align
from train_lightgbm import DATA, OUTPUT as BASE, TARGET, require, valid_probabilities


OUTPUT = BASE.parent / "s6e11_round7"
HISTORY = BASE.parent / "experiments_v2.csv"


def rebuild_blend(train, test, template):
    round6 = BASE.parent / "s6e11_round6"
    archived = round6 / "lightgbm_seed_average_nested_blend"
    light = round6 / "lightgbm_seed_average"
    config = read_json(archived / "params.json")
    cat = Path(config["components"][1])
    champ = BASE.parent / "s6e11_round4" / "nested_weighted_blend"
    folds = align(pd.read_csv(BASE / "folds.csv"), train.id, "fraud folds").fold.to_numpy()
    y = train[TARGET].to_numpy()
    args = train.id, test.id, y, folds
    a, b, saved, local = [load_predictions(d, *args) for d in (light, cat, archived, champ)]
    weights = np.asarray(config["weights_lgb_by_fold"])
    require(weights.shape == (5,) and set(folds) == set(range(1, 6)), "Unexpected fold weights")
    require(np.allclose(config["weights_cat_by_fold"], 1-weights, atol=1e-16, rtol=0),
            "Invalid CatBoost weights")
    fold_weights = weights[folds.astype(int)-1]
    w = float(weights.mean())
    require(abs(w-config["test_weight_lgb"]) < 1e-16
            and abs(1-w-config["test_weight_cat"]) < 1e-16, "Test weights differ from OOF weight means")
    p = fold_weights*a[0] + (1-fold_weights)*b[0]
    q = w*a[1] + (1-w)*b[1]
    require(np.allclose(p, saved[0], rtol=0, atol=3e-16)
            and np.allclose(q, saved[1], rtol=0, atol=3e-16), "A2 predictions did not reproduce")
    scores = score(y, p, folds)
    require(f"{scores[0]:.6f}" == "0.947256", f"A2 OOF mismatch: {scores[0]}")
    count = (len(q)+99)//100
    def top(values):
        return set(test.id.iloc[np.lexsort((test.id.to_numpy(), -values))[:count]])
    overlap = len(top(q) & top(local[1]))
    correlation = float(spearmanr(q, local[1]).statistic)
    d = OUTPUT / "seed_average_nested_blend"
    d.mkdir(parents=True)
    pd.DataFrame(dict(id=train.id,fold=folds,is_fraud=y,prediction=p)).to_csv(d/"oof.csv",index=False)
    pd.DataFrame(dict(id=test.id,prediction=q)).to_csv(d/"test_pred.csv",index=False)
    submission = template.assign(is_fraud=template.id.map(pd.Series(q,index=test.id)))
    path = d/"submission.csv"
    submission.to_csv(path,index=False)
    check = pd.read_csv(path)
    require(check.columns.tolist()==["id",TARGET] and len(check)==299984 and check.id.is_unique
            and check.id.equals(template.id) and valid_probabilities(check[TARGET].to_numpy())
            and np.allclose(check[TARGET],submission[TARGET],atol=2e-16,rtol=0), "Invalid A2 submission")
    write_json(d/"params.json",config)
    metrics = dict(oof_auc=scores[0],fold_auc=scores[1:],fold_best_iteration=[None]*5,fold_fit_seconds=[None]*5,
                   test_weight_lightgbm=w,test_weight_catboost=1-w,test_spearman=correlation,
                   top_one_percent_size=count,top_one_percent_overlap=overlap,
                   top_one_percent_overlap_fraction=overlap/count,
                   top_one_percent_rounding="ceil; ties by ascending id",
                   missing={"training":"Rebuilt from archived predictions; no fit."})
    write_json(d/"metrics.json",metrics)
    write_json(d/"source.json", {str(folder.resolve()):[str((folder/f).resolve()) for f in files]
        for folder,files in ((archived,["oof.csv","test_pred.csv","params.json","metrics.json"]),
                             (light,["oof.csv","test_pred.csv"]),(cat,["oof.csv","test_pred.csv"]),
                             (champ,["oof.csv","test_pred.csv"]),
                             (BASE,["folds.csv"]),(DATA,["sample_submission.csv"]))})
    print("A2:",metrics,flush=True)
    return scores, path


def distribution_report(x, y, features, categories):
    rows = []
    for feature in features:
        for label in (0,1):
            values = x.loc[y==label,feature]
            if feature in categories or pd.api.types.is_bool_dtype(values.dtype):
                for level, proportion in values.value_counts(normalize=True,dropna=False).items():
                    rows.append(dict(feature=feature,source=label,statistic="share",category=level,value=proportion))
            else:
                values = values.astype(float)
                stats = {"mean":values.mean()} | {f"p{int(q*100):02}":v for q,v in
                    values.quantile([.05,.25,.50,.75,.95]).items()}
                rows.extend(dict(feature=feature,source=label,statistic=k,value=v) for k,v in stats.items())
    return pd.DataFrame(rows)


def adversarial(train,test):
    d = OUTPUT/"adversarial_validation"
    d.mkdir()
    base = read_json(BASE/"params.json")
    features,categories,params = base["features"],base["categorical_features"],base["model_params"]
    require(len(features)==24 and len(categories)==6 and not {"id",TARGET}.intersection(features),
            "Unexpected predictor list")
    x = pd.concat([train[features],test[features]],ignore_index=True)
    y = np.r_[np.zeros(len(train),dtype=np.int8),np.ones(len(test),dtype=np.int8)]
    ids = pd.concat([train.id,test.id],ignore_index=True)
    require(ids.is_unique and ids.notna().all(), "Official train/test IDs overlap")
    split = dict(n_splits=5,shuffle=True,random_state=42)
    oof = np.full(len(x),np.nan)
    test_mean = np.zeros(len(test))
    fold_ids = np.zeros(len(x),dtype=np.int8)
    details, gains = [], []
    for i,(fit,valid) in enumerate(StratifiedKFold(**split).split(x,y),1):
        require(not fold_ids[valid].any(), "Duplicate validation row")
        a,b,t = x.iloc[fit].copy(),x.iloc[valid].copy(),x.iloc[len(train):].copy()
        for c in categories:
            levels = sorted(a[c].dropna().unique())
            dtype = pd.CategoricalDtype(levels)
            a[c],b[c] = a[c].astype(dtype),b[c].astype(dtype)
            t[c] = t[c].astype(dtype)
        model = lgb.LGBMClassifier(**params)
        started = perf_counter()
        model.fit(a,y[fit],eval_X=b,eval_y=y[valid],eval_metric="auc",categorical_feature=categories,
                  callbacks=[lgb.early_stopping(base["early_stopping_rounds"],first_metric_only=True,verbose=False)])
        elapsed = perf_counter()-started
        best = model.best_iteration_
        require(best>0 and model.classes_.tolist()==[0,1], "Invalid fitted LightGBM")
        oof[valid] = model.predict_proba(b,num_iteration=best)[:,1]
        test_mean += model.predict_proba(t,num_iteration=best)[:,1]/5
        fold_ids[valid] = i
        auc = roc_auc_score(y[valid],oof[valid])
        require(abs(auc-model.best_score_["valid_0"]["auc"])<1e-12,"Adversarial fold AUC mismatch")
        gain = model.booster_.feature_importance(importance_type="gain",iteration=best)
        require(gain.sum()>0,"Missing adversarial feature gain")
        gains.append(gain)
        details.append(dict(fold=i,auc=auc,best_iteration=best,fit_seconds=elapsed))
        print("Adversarial",details[-1],flush=True)
    require((fold_ids>0).all() and valid_probabilities(oof),"Incomplete adversarial OOF")
    output = pd.DataFrame(dict(id=ids,fold=fold_ids,is_test=y,prediction=oof))
    output.to_csv(d/"oof.csv",index=False)
    output[["id","fold","is_test"]].to_csv(d/"folds.csv",index=False)
    require(valid_probabilities(test_mean),"Invalid averaged source scores")
    pd.DataFrame(dict(id=test.id,prediction=test_mean)).to_csv(d/"test_pred.csv",index=False)
    overall = roc_auc_score(y,oof)
    gain_sum = np.sum(gains,axis=0)
    imp = pd.DataFrame(dict(feature=features,gain=gain_sum,gain_share=gain_sum/gain_sum.sum())).sort_values(
        ["gain","feature"],ascending=[False,True],ignore_index=True)
    imp.to_csv(d/"gain_importance.csv",index=False)
    if overall>.55:
        distribution_report(x,y,imp.feature.head(3),categories).to_csv(d/"top3_distributions.csv",index=False)
    write_json(d/"params.json",dict(model_params=params,splitter=split,features=features,
        categorical_features=categories,early_stopping_rounds=base["early_stopping_rounds"],
        label_mapping={"0":"train.csv","1":"test.csv"},
        test_pred_kind="five-fold mean source probability; may include in-sample scores; not used for AUC"))
    write_json(d/"metrics.json",dict(oof_auc=overall,fold_auc=[v["auc"] for v in details],folds=details,
        fold_best_iteration=[v["best_iteration"] for v in details],fold_fit_seconds=[v["fit_seconds"] for v in details],
        total_fit_seconds=sum(v["fit_seconds"] for v in details),
        gain_top10=imp.head(10).to_dict(orient="records")))
    print("Adversarial OOF",overall,flush=True)
    return [overall,*[v["auc"] for v in details]]


def main():
    require(not OUTPUT.exists(),"Round7 already exists")
    train,test,template = (pd.read_csv(DATA/f"{n}.csv") for n in ("train","test","sample_submission"))
    require(len(train)==699960 and len(test)==len(template)==299984
            and all(f.id.is_unique for f in (train,test,template)) and set(test.id)==set(template.id)
            and template.columns.tolist()==["id",TARGET],"Unexpected official data")
    blend,submission = rebuild_blend(train,test,template)
    adv = adversarial(train,test)
    rows = []
    for name,description,scores,path in (
        ("seed_average_nested_blend","Round6 A2 archived prediction and submission verification",blend,submission),
        ("adversarial_validation","Train versus test source diagnosis; AUC is not fraud AUC",adv,None),
    ):
        rows.append(dict(round=7,experiment=name,description=description,oof_auc=scores[0],
            **{f"fold{i}_auc":scores[i] for i in range(1,6)},output_dir=(OUTPUT/name).relative_to(Path.cwd()).as_posix(),
            submission_path=path.relative_to(Path.cwd()).as_posix() if path else ""))
    pd.DataFrame(rows).to_csv(OUTPUT/"summary.csv",index=False)
    with HISTORY.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        columns=reader.fieldnames
        old=list(reader)
    require(not any(row["round"]=="7" for row in old),"Round7 already recorded")
    temp=HISTORY.with_suffix(".round7.tmp")
    with temp.open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(old+rows)
    temp.replace(HISTORY)


if __name__ == "__main__":
    main()

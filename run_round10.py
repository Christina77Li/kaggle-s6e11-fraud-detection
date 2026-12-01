"""Diagnose digit and exact-value target encodings on the fixed fraud folds."""

import csv
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import run_round5 as shared
from train_catboost import align
from train_lightgbm import DATA, OUTPUT as BASE, require


OUT = BASE.parent / "s6e11_round10"
CHAMPION = BASE.parent / "s6e11_round8" / "nested_weighted_blend_zone"
ALPHA = 10
GATE = 0.0002


def attributes(s):
    integer = s.str.extract(r"^([0-9]+)", expand=False)
    frac = s.str.extract(r"\.([0-9]+)$", expand=False).fillna("")
    return {
        "n_decimals": frac.str.len(),
        "last_digit": s.str[-1],
        "first_digit": s.str.extract(r"([1-9])", expand=False).fillna("0"),
        "int_last_digit": integer.str[-1],
        "frac_str": frac,
        "str_len": s.str.len(),
        "is_integer_valued": frac.str.fullmatch(r"0*"),
    }


def rates(codes, y, fit, size, smoothing=ALPHA):
    counts = np.bincount(codes[fit], minlength=size)
    positives = np.bincount(codes[fit], weights=y[fit], minlength=size)
    return (positives + smoothing * y[fit].mean()) / (counts + smoothing)


def logistic(x_fit, x_val, labels):
    scaler = StandardScaler().fit(x_fit)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=300)
    model.fit(scaler.transform(x_fit), labels)
    require(model.n_iter_.max() < 300, "Logistic diagnostic did not converge")
    return model.predict_proba(scaler.transform(x_val))[:, 1]


def conditional(codes, size, y, fold, logit):
    simple, added = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for i in range(1, 6):
        valid = fold == i
        encoded = np.full(len(y), np.nan)
        encoded[valid] = rates(codes, y, ~valid, size)[codes[valid]]
        for j in range(1, 6):
            if j == i:
                continue
            inner = fold == j
            encoded[inner] = rates(codes, y, ~(valid | inner), size)[codes[inner]]
        require(np.isfinite(encoded).all(), "Incomplete inner or outer encoding")
        simple[valid] = encoded[valid]
        design = np.column_stack([logit, encoded])
        added[valid] = logistic(design[~valid], design[valid], y[~valid])
    return roc_auc_score(y, simple), roc_auc_score(y, added)


def fit_trees(name, chosen, train, test, raw, raw_test, y, fold, settings, *,
              output=OUT, native_fields=(), seed=42):
    x, xt = train[settings["features"]], test[settings["features"]]
    cats = settings.get("categorical_features")
    if cats is None:
        cats = shared.read_json(BASE/"params.json")["categorical_features"]
    inner_folds = settings.get("inner_folds", 5)
    inner_seed = settings.get("inner_seed", 42)
    smoothing = settings.get("smoothing", ALPHA)
    params = settings["model_params"] | {"random_state": seed}
    native_names = [f"{field}_frac_str_cat" for field in native_fields]
    native = {
        name: (attributes(raw[field])["frac_str"], attributes(raw_test[field])["frac_str"])
        for field, name in zip(native_fields, native_names)
    }
    codes = {}
    for field, attr in chosen:
        a = raw[field] if attr == "exact_value" else attributes(raw[field])[attr]
        b = raw_test[field] if attr == "exact_value" else attributes(raw_test[field])[attr]
        joined, levels = pd.factorize(pd.concat([a,b],ignore_index=True))
        codes[(field,attr)] = joined[:len(y)],joined[len(y):],len(levels)
    p, q, details = np.full(len(y),np.nan),np.zeros(len(test)),[]
    for i in range(1,6):
        valid = fold==i
        fit_ids=np.flatnonzero(~valid)
        a,b,t=x.iloc[fit_ids].copy(),x.loc[valid].copy(),xt.copy()
        inner=list(StratifiedKFold(n_splits=inner_folds,shuffle=True,random_state=inner_seed).split(fit_ids,y[fit_ids]))
        for (field,attr),(tr,te,k) in codes.items():
            col=f"{field}_{attr}_te"
            values=np.full(len(fit_ids),np.nan)
            for f,v in inner:
                values[v]=rates(tr[fit_ids],y[fit_ids],f,k,smoothing)[tr[fit_ids[v]]]
            lookup=rates(tr,y,~valid,k,smoothing)
            require(np.isfinite(values).all(),"Incomplete five-fold inner encoding")
            a[col],b[col],t[col]=values,lookup[tr[valid]],lookup[te]
        for c in cats:
            dtype=pd.CategoricalDtype(sorted(a[c].dropna().unique()))
            for frame in (a,b,t):
                frame[c]=frame[c].astype(dtype)
        for col,(tr,te) in native.items():
            levels=sorted(tr.iloc[fit_ids].unique())
            unseen="__UNSEEN__"
            dtype=pd.CategoricalDtype([*levels,unseen])
            a[col]=tr.iloc[fit_ids].astype(dtype)
            b[col]=tr.loc[valid].where(tr.loc[valid].isin(levels),unseen).astype(dtype)
            t[col]=te.where(te.isin(levels),unseen).astype(dtype)
        model=lgb.LGBMClassifier(**params)
        started=perf_counter()
        model.fit(a,y[~valid],eval_X=b,eval_y=y[valid],eval_metric="auc",categorical_feature=cats+native_names,
                  callbacks=[lgb.early_stopping(settings["early_stopping_rounds"],first_metric_only=True,verbose=False)])
        elapsed=perf_counter()-started
        best=model.best_iteration_
        require(best>0 and model.classes_.tolist()==[0,1],"Invalid LightGBM fit")
        p[valid]=model.predict_proba(b,num_iteration=best)[:,1]
        q+=model.predict_proba(t,num_iteration=best)[:,1]/5
        details.append(dict(best_iteration=best,fit_seconds=elapsed))
        print(name,i,details[-1],flush=True)
    pred=p,q,shared.score(y,p,fold)
    metrics=shared.save_predictions(output/name,pred,train.id,test.id,y,fold,dict(
        model_params=params,features=a.columns.tolist(),selected=chosen,inner_folds=inner_folds,inner_seed=inner_seed,
        early_stopping_rounds=settings["early_stopping_rounds"],smoothing=smoothing,
        categorical_features=cats+native_names,native_frac_fields=list(native_fields),
        native_unseen_category="__UNSEEN__" if native_fields else None),details)
    return pred,metrics


def main():
    require(not OUT.exists(),"Round10 already exists")
    numeric=shared.NUMERIC
    raw=pd.read_csv(DATA/"train.csv",dtype=str,keep_default_na=False,usecols=["id","is_fraud",*numeric])
    raw_test=pd.read_csv(DATA/"test.csv",dtype=str,keep_default_na=False,usecols=["id",*numeric])
    require(len(raw)==699960 and len(raw_test)==299984 and raw.id.is_unique and raw_test.id.is_unique,
            "Invalid official CSV IDs")
    require(set(raw.is_fraud)=={"0.0","1.0"},"Unexpected labels")
    y=raw.is_fraud.eq("1.0").to_numpy(dtype=np.int8)
    fold=align(pd.read_csv(BASE/"folds.csv",dtype={"id":str}),raw.id,"fixed folds").fold.to_numpy()
    pred=align(pd.read_csv(CHAMPION/"oof.csv",dtype={"id":str}),raw.id,"champion")
    require(np.array_equal(pred.is_fraud,y) and np.array_equal(pred.fold,fold),"Champion alignment mismatch")
    p=pred.prediction.to_numpy()
    champion_auc=roc_auc_score(y,p)
    require(f"{champion_auc:.6f}"=="0.947303","Champion AUC mismatch")
    eps=0.5/len(y)
    bounded=np.clip(p,eps,1-eps)
    logit=np.log(bounded)-np.log1p(-bounded)
    control=np.full(len(y),np.nan)
    for i in range(1,6):
        v=fold==i
        control[v]=logistic(logit[~v,None],logit[v,None],y[~v])
    ref=roc_auc_score(y,control)
    require(f"{ref:.6f}"=="0.947254","Logit control did not reproduce")
    print("Logit control",ref,flush=True)
    a_rows,b_rows,skips=[],[],[]
    for field in numeric:
        for key,values in attributes(raw[field]).items():
            codes,levels=pd.factorize(values)
            if len(levels)==1:
                skips.append(dict(field=field,attribute=key))
                continue
            alone,auc=conditional(codes,len(levels),y,fold,logit)
            a_rows.append(dict(field=field,attribute=key,train_distinct=len(levels),
                               single_oof_auc=alone,conditional_auc=auc,conditional_delta=auc-ref))
        codes,levels=pd.factorize(raw[field])
        sizes=np.bincount(codes)
        alone,auc=conditional(codes,len(levels),y,fold,logit)
        test_values=raw_test[field]
        distinct=test_values.drop_duplicates()
        b_rows.append(dict(field=field,attribute="exact_value",train_distinct=len(levels),
            train_singleton_values=int((sizes==1).sum()),train_singleton_value_share=float((sizes==1).mean()),
            train_singleton_row_share=float((sizes==1).sum()/len(y)),test_distinct=len(distinct),
            test_seen_value_share=float(distinct.isin(levels).mean()),test_seen_row_share=float(test_values.isin(levels).mean()),
            single_oof_auc=alone,conditional_auc=auc,conditional_delta=auc-ref))
        print(field,"exact Δ",auc-ref,flush=True)
    require(len(a_rows)+len(skips)==77 and len(b_rows)==11,"Incomplete attribute coverage")
    a_rows.sort(key=lambda r:r["conditional_delta"],reverse=True)
    b_rows.sort(key=lambda r:r["conditional_delta"],reverse=True)
    chosen=[(r["field"],r["attribute"]) for r in a_rows+b_rows if r["conditional_delta"]>GATE]
    OUT.mkdir()
    pd.DataFrame(a_rows).to_csv(OUT/"A_digit_attributes.csv",index=False)
    pd.DataFrame(b_rows).to_csv(OUT/"B_exact_values.csv",index=False)
    c_rows=[]
    if chosen:
        train,test=(pd.read_csv(DATA/f"{n}.csv") for n in ("train","test"))
        require(train.id.astype(str).eq(raw.id).all() and test.id.astype(str).eq(raw_test.id).all(),"ID mismatch")
        base_dir=BASE.parent/"s6e11_round2/lightgbm_tuned"
        baseline=shared.load_predictions(base_dir,train.id,test.id,y,fold)
        require(f"{baseline[2][0]:.6f}"=="0.947156","Seed 42 baseline mismatch")
        settings=shared.read_json(base_dir/"params.json")
        model_args=train,test,raw,raw_test,y,fold,settings
        full,metrics=fit_trees("C_digit_te",chosen,*model_args)
        effect=shared.bootstrap(full,baseline,y,OUT,"C_vs_seed42_baseline")
        shared.write_json(OUT/"C_digit_te/metrics.json",metrics|{"feature_diagnostic":effect})
        c_rows.append(dict(name="C_digit_te",oof_auc=full[2][0],**effect))
        if effect["delta_auc"]>0.001:
            for field in sorted({f for f,_ in chosen}):
                name=f"C_without_{field}"
                values,metrics=fit_trees(name,[pair for pair in chosen if pair[0]!=field],*model_args)
                shared.write_json(OUT/name/"metrics.json",metrics)
                c_rows.append(dict(name=name,oof_auc=values[2][0],delta_auc=values[2][0]-baseline[2][0],
                                   delta_vs_full=values[2][0]-full[2][0]))
        pd.DataFrame(c_rows).to_csv(OUT/"C_ablation.csv",index=False)
    shared.write_json(OUT/"diagnostics.json",dict(champion_auc=champion_auc,logit_only_oof_auc=ref,
        smoothing=ALPHA,threshold=GATE,conditioned_on="archived OOF champion logit with round9 clipping/scaling",
        target_encoding="all levels; outer-train-only validation mapping; inner OOF training mapping",
        skipped_constant=skips,digit_attributes=a_rows,exact_values=b_rows,
        C_executed=bool(chosen),C_features=chosen,C_results=c_rows))
    hist=shared.HISTORY
    with hist.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        columns=reader.fieldnames
        prev=list(reader)
    require(not any(r["round"]=="10" for r in prev),"Round10 already recorded")
    summary=[
        dict(round=10,experiment="digit_attribute_diagnostics",description=f"{len(a_rows)} conditional diagnostics only",output_dir=OUT.as_posix()),
        dict(round=10,experiment="exact_value_diagnostics",description="11 conditional diagnostics only",output_dir=OUT.as_posix()),
    ]
    summary.extend(dict(round=10,experiment=r["name"],description="Seed 42 feature diagnostic",
                        oof_auc=r["oof_auc"],output_dir=(OUT/r["name"]).as_posix()) for r in c_rows)
    pd.DataFrame(summary).to_csv(OUT/"summary.csv",index=False)
    temp=hist.with_suffix(".round10.tmp")
    with temp.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        w.writerows(prev+summary)
    temp.replace(hist)
    print("A",len(a_rows),"B",len(b_rows),"C selected",chosen,flush=True)


if __name__ == "__main__":
    main()

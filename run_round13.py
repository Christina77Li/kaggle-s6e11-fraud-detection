"""Time-bounded round13 search, cross-validation, and champion evaluation."""

import csv
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import run_round5 as common
from run_round10 import attributes, rates
from run_round11 import OLD_CAT, OLD_LGB, SEEDS, adjust, zone
from train_catboost import RISKS, align
from train_lightgbm import DATA, OUTPUT as BASE, require, valid_probabilities


OUT = BASE.parent / "s6e11_round13"
R12 = BASE.parent / "s6e11_round12"
CHAMP = R12 / "C1_zone"
CAT = BASE.parent / "s6e11_round11/B_catboost_new"
BUDGET = 4*3600
SEARCH_SECONDS = 3600


class Deadline(RuntimeError):
    pass


def check(deadline):
    if time.time() >= deadline:
        raise Deadline("Training time budget reached")


def lgb_stop(deadline):
    def callback(_):
        check(deadline)
    callback.order = 5
    return callback


class CatStop:
    def __init__(self, deadline):
        self.deadline = deadline

    def after_iteration(self, _):
        return time.time() < self.deadline


def staged_features(tr, te, raw, raw_test, y, fold, settings, chosen, deadline):
    x, xt = tr[settings["features"]], te[settings["features"]]
    categories = common.read_json(BASE/"params.json")["categorical_features"]
    codes = []
    for field, attr in chosen:
        a = raw[field] if attr=="exact_value" else attributes(raw[field])[attr]
        b = raw_test[field] if attr=="exact_value" else attributes(raw_test[field])[attr]
        labels, levels = pd.factorize(pd.concat([a,b],ignore_index=True))
        require((labels>=0).all(),"Unexpected blank category")
        codes.append((f"{field}_{attr}_te",labels[:len(y)],labels[len(y):],len(levels)))
    result=[]
    for i in range(1,6):
        check(deadline)
        v=fold==i
        fi=np.flatnonzero(~v)
        a,b,t=x.iloc[fi].copy(),x.loc[v].copy(),xt.copy()
        inner=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(fi,y[fi]))
        for name,tc,tt,k in codes:
            c=tc[fi]
            enc=np.empty(len(fi))
            for fit,val in inner:
                enc[val]=rates(c,y[fi],fit,k)[c[val]]
            lookup=rates(tc,y,~v,k)
            a[name],b[name],t[name]=enc,lookup[tc[v]],lookup[tt]
        for name in categories:
            dtype=pd.CategoricalDtype(sorted(a[name].dropna().unique()))
            for frame in (a,b,t):
                frame[name]=frame[name].astype(dtype)
        result.append((v,a,b,t,y[~v],y[v]))
    return result,categories


def fit_lgb(fold_data, params, categories, patience, deadline):
    _,a,b,_,ya,yb=fold_data
    check(deadline)
    start=time.perf_counter()
    model=lgb.LGBMClassifier(**params)
    model.fit(a,ya,eval_X=b,eval_y=yb,eval_metric="auc",categorical_feature=categories,
              callbacks=[lgb_stop(deadline),lgb.early_stopping(patience,first_metric_only=True,verbose=False)])
    return model,time.perf_counter()-start


def search(dataset,categories,settings,deadline):
    params=settings["model_params"]
    patience=settings["early_stopping_rounds"]
    path=OUT/"search"
    path.mkdir()
    sampler=optuna.samplers.TPESampler(seed=42)
    study=optuna.create_study(storage=f"sqlite:///{(path/'study.sqlite3').as_posix()}",
                            direction="maximize",sampler=sampler,study_name="round13")
    search_start=time.time()
    limit=min(search_start+SEARCH_SECONDS,deadline-1200)
    require(limit>search_start,"Insufficient time to start search")
    common.write_json(path/"config.json",dict(timeout=3600,folds=[1,2,3],seed=42,learning_rate=.02,
        num_leaves=[8,64],min_child_samples=[50,500],feature_fraction=[.5,.9],bagging_fraction=[.6,.9],
        bagging_freq=1,regularization="exact zero branch or log-uniform 1e-8..10",
        optuna_version=optuna.__version__,search_start_epoch=search_start))
    def objective(trial):
        candidate={
            "num_leaves":trial.suggest_int("num_leaves",8,64),
            "min_child_samples":trial.suggest_int("min_child_samples",50,500),
            "feature_fraction":trial.suggest_float("feature_fraction",.5,.9),
            "bagging_fraction":trial.suggest_float("bagging_fraction",.6,.9),
        }
        for name in ("lambda_l1","lambda_l2"):
            zero=trial.suggest_categorical(f"{name}_zero",[False,True])
            candidate[name]=0.0 if zero else trial.suggest_float(name,1e-8,10,log=True)
        effective=params|candidate|dict(learning_rate=.02,subsample_freq=1)
        trial.set_user_attr("effective_parameters",effective)
        scores,rounds,seconds=[],[],[]
        try:
            for fold_data in dataset[:3]:
                model,elapsed=fit_lgb(fold_data,effective,categories,patience,limit)
                scores.append(model.best_score_["valid_0"]["auc"])
                rounds.append(model.best_iteration_)
                seconds.append(elapsed)
        except Deadline as error:
            raise optuna.TrialPruned(str(error)) from error
        trial.set_user_attr("fold_auc",scores)
        trial.set_user_attr("best_iterations",rounds)
        trial.set_user_attr("fold_fit_seconds",seconds)
        return float(np.mean(scores))
    study.enqueue_trial({**{k:params[k] for k in ("num_leaves","min_child_samples","feature_fraction","bagging_fraction","lambda_l1","lambda_l2")},
                         "lambda_l1_zero":False,"lambda_l2_zero":False})
    def save_trial(current,_):
        current.trials_dataframe().to_csv(path/"trials.csv",index=False)
        if time.time()>=limit:
            current.stop()
    study.optimize(objective,timeout=SEARCH_SECONDS,callbacks=[save_trial])
    best=study.best_trial
    result=dict(trial=best.number,mean_auc=best.value,fold_auc=best.user_attrs["fold_auc"],
                fold_fit_seconds=best.user_attrs["fold_fit_seconds"],
                model_params=best.user_attrs["effective_parameters"],seconds=time.time()-search_start,
                complete_trials=sum(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials),
                pruned_trials=sum(t.state==optuna.trial.TrialState.PRUNED for t in study.trials))
    common.write_json(path/"best.json",result)
    print("Search complete",result,flush=True)
    return result


def five_seeds(dataset,categories,settings,params,args,deadline):
    ids,test_ids,y,fold=args
    all_pred,all_times,all_rounds,seed_scores=[],[],[],[]
    for seed in SEEDS:
        p,q,details=np.full(len(y),np.nan),np.zeros(len(test_ids)),[]
        for i,d in enumerate(dataset,1):
            mask,_,hold,test,_,_=d
            model,sec=fit_lgb(d,params|{"random_state":seed},categories,settings["early_stopping_rounds"],deadline)
            best=model.best_iteration_
            p[mask]=model.predict_proba(hold,num_iteration=best)[:,1]
            q+=model.predict_proba(test,num_iteration=best)[:,1]/5
            auc=roc_auc_score(y[mask],p[mask])
            require(abs(auc-model.best_score_["valid_0"]["auc"])<1e-12,"Validation AUC mismatch")
            details.append(dict(best_iteration=best,fit_seconds=sec))
            print("A seed",seed,"fold",i,"best",best,"seconds",sec,flush=True)
        value=p,q,common.score(y,p,fold)
        d=OUT/f"A_seed_{seed}"
        m=common.save_predictions(d,value,*args,dict(model_params=params|{"random_state":seed}),details)
        common.write_json(d/"metrics.json",m)
        all_pred.append(value)
        all_times.append(m["fold_fit_seconds"])
        all_rounds.append(m["fold_best_iteration"])
        seed_scores.append(value[2][0])
    p,q=[np.mean([pred[i] for pred in all_pred],axis=0) for i in (0,1)]
    value=p,q,common.score(y,p,fold)
    d=OUT/"A_lightgbm_five_seed"
    m=common.save_predictions(d,value,*args,dict(model_params=params,seeds=SEEDS),[])
    common.write_json(d/"metrics.json",m|dict(total_fit_seconds=float(np.sum(all_times)),seed_auc=dict(zip(SEEDS,seed_scores)),
        fit_seconds_by_seed=dict(zip(SEEDS,all_times)),best_iteration_by_seed=dict(zip(SEEDS,all_rounds))))
    return value,float(np.sum(all_times))


def new_cat(tr,te,raw,raw_test,args,deadline):
    _,_,y,fold=args
    cfg=common.read_json(CAT/"params.json")
    base=common.read_json(OLD_CAT/"params.json")
    params=cfg["model_params"]
    cats=base["categorical_features"][:]
    x,xt=tr[base["features"]].copy(),te[base["features"]].copy()
    for c in cats:
        x[c],xt[c]=x[c].astype(str),xt[c].astype(str)
    for c in RISKS:
        x[c],xt[c]=x[c].astype("int8"),xt[c].astype("int8")
    for field in ("customer_age","card_age_months"):
        name=f"{field}_string_cat"
        cats.append(name)
        x[name],xt[name]=raw[field],raw_test[field]
    for field in ("hours_since_last_txn","amount_usd","distance_from_home_km","account_balance_usd"):
        name=f"{field}_frac_str_cat"
        cats.append(name)
        x[name],xt[name]=attributes(raw[field])["frac_str"],attributes(raw_test[field])["frac_str"]
    pool=Pool(xt,cat_features=cats,thread_count=params["thread_count"])
    p,q,details=np.full(len(y),np.nan),np.zeros(len(te)),[]
    for i in range(1,6):
        check(deadline)
        v=fold==i
        a=Pool(x.loc[~v],y[~v],cat_features=cats,thread_count=params["thread_count"])
        b=Pool(x.loc[v],y[v],cat_features=cats,thread_count=params["thread_count"])
        model=CatBoostClassifier(**params)
        start=time.perf_counter()
        model.fit(a,eval_set=b,callbacks=[CatStop(deadline)])
        sec=time.perf_counter()-start
        check(deadline)
        best=model.get_best_iteration()+1
        p[v]=model.predict_proba(b,ntree_end=best)[:,1]
        q+=model.predict_proba(pool,ntree_end=best)[:,1]/5
        auc=roc_auc_score(y[v],p[v])
        require(abs(auc-model.get_best_score()["validation"]["AUC"])<1e-12,"CatBoost AUC mismatch")
        details.append(dict(best_iteration=best,fit_seconds=sec))
        print("B CatBoost fold",i,"AUC",auc,"best",best,"seconds",sec,flush=True)
        if i<5:
            remaining=time.time()
            avg=np.mean([d["fit_seconds"] for d in details])
            if remaining+1.30*avg*(5-i)+60>=deadline or 1.30*avg*5>7200:
                common.write_json(OUT/"B_partial_metrics.json",dict(folds_completed=i,fold_training=details))
                raise Deadline("Remaining CatBoost folds are projected to exceed the budget")
    value=p,q,common.score(y,p,fold)
    d=OUT/"B_catboost"
    m=common.save_predictions(d,value,*args,dict(model_params=params,categorical_features=cats,
        features=x.columns.tolist(),single_seed=42),details)
    common.write_json(d/"metrics.json",m)
    return value,m["total_fit_seconds"]


def candidate(name,light,cat,args,champ,z,zt,grid,light_source,cat_source):
    _,_,y,fold=args
    pred,chosen,w,weights=common.nested(light,cat,y,fold,grid)
    p,q=adjust(pred[0],z),adjust(pred[1],zt)
    value=p,q,common.score(y,p,fold)
    comp=common.bootstrap(value,champ,y,OUT,f"{name}_vs_C1")
    d=OUT/name
    m=common.save_predictions(d,value,*args,dict(grid=grid,weights_lgb_by_fold=chosen,
       test_weight_lgb=w,test_weight_catboost=1-w,lightgbm=light_source,catboost=cat_source,zone_source="round8"),[])
    common.write_json(d/"metrics.json",m|dict(champion_comparison=comp,zone_test_count=int(zt.sum())))
    pd.DataFrame(weights).to_csv(d/"nested_weights.csv",index=False)
    return value,comp


def history(rows):
    p=common.HISTORY
    with p.open(encoding="utf-8-sig",newline="") as f:
        r=csv.DictReader(f)
        columns=r.fieldnames
        prev=list(r)
    require(not any(r["round"]=="13" for r in prev),"Round13 already entered")
    t=p.with_suffix(".round13.tmp")
    with t.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction="ignore")
        w.writeheader()
        w.writerows(prev+rows)
    t.replace(p)


def main():
    common.OUTPUT=OUT
    started=float((OUT/"start_epoch.txt").read_text(encoding="utf-8-sig").strip())
    deadline=started+BUDGET-60
    check(deadline)
    require(not (OUT/"decision.json").exists(),"Round13 already completed")
    tr,te,template=(pd.read_csv(DATA/f"{n}.csv") for n in ("train","test","sample_submission"))
    raw,raw_test=(pd.read_csv(DATA/f"{n}.csv",dtype=str,keep_default_na=False,
        usecols=["id",*common.NUMERIC]) for n in ("train","test"))
    require(len(tr)==699960 and len(te)==len(template)==299984 and align(template,te.id,"template").id.equals(te.id)
            and tr.id.is_unique and te.id.is_unique and tr.id.astype(str).equals(raw.id)
            and te.id.astype(str).equals(raw_test.id),"Unexpected data")
    y=tr.is_fraud.to_numpy(dtype=np.int8)
    fold=align(pd.read_csv(BASE/"folds.csv"),tr.id,"fold map").fold.to_numpy()
    require(set(fold)==set(range(1,6)) and set(y)=={0,1},"Invalid folds or labels")
    args=tr.id,te.id,y,fold
    z,zt=zone(tr),zone(te)
    require(z.sum()==39149 and zt.sum()==16730 and y[z].sum()==0,"Zone changed")
    old=common.load_predictions(R12/"B_lightgbm_five_seed",*args)
    champion=common.load_predictions(CHAMP,*args)
    cat=common.load_predictions(CAT,*args)
    require(f"{champion[2][0]:.6f}"=="0.949300","Unexpected champion AUC")
    grid=common.read_json(CHAMP/"params.json")["grid"]
    chosen=common.read_json(R12/"A_selection.json")["features"]
    require(len(chosen)==27,"Unexpected F**")
    settings=common.read_json(OLD_LGB/"params.json")
    data,categories=staged_features(tr,te,raw,raw_test,y,fold,settings,chosen,deadline)
    best=search(data,categories,settings,deadline)
    variants,skipped,rows={},[],[]
    try:
        projected_fit=25*1.30*max(best["fold_fit_seconds"])+120
        if time.time()+projected_fit>=deadline:
            raise Deadline("Insufficient time for five-seed retraining")
        light,sec=five_seeds(data,categories,settings,best["model_params"],args,deadline)
    except Deadline as error:
        skipped.extend([f"A five-seed/C1 comparison: {error}","B prerequisite A not completed"])
        light=None
    del data
    analysis=None
    if light is not None:
        delta=np.array(light[2])-old[2]
        analysis=dict(oof_auc=light[2][0],baseline_auc=old[2][0],delta_vs_round12=delta[0],
                      fold_deltas=delta[1:].tolist(),folds_1_3_mean_delta=float(delta[1:4].mean()),
                      folds_4_5_mean_delta=float(delta[4:6].mean()),fit_seconds=sec)
        common.write_json(OUT/"A_lightgbm_comparison.json",analysis)
        variants["D1_zone"]=candidate("D1_zone",light,cat,args,champion,z,zt,grid,
                                     "A_lightgbm_five_seed",CAT.as_posix())
        historical=common.read_json(CAT/"metrics.json")["total_fit_seconds"]
        b_estimate=historical*1.75+180
        if b_estimate>7200 or time.time()+b_estimate>=deadline:
            skipped.append(f"B projected {b_estimate:.0f}s exceeds remaining or rule limit")
        else:
            try:
                new,sec_b=new_cat(tr,te,raw,raw_test,args,deadline)
                best_light,source=(light,"A_lightgbm_five_seed") if light[2][0]>old[2][0] else (old,(R12/"B_lightgbm_five_seed").as_posix())
                variants["D2_zone"]=candidate("D2_zone",best_light,new,args,champion,z,zt,grid,source,"B_catboost")
                rows.append(dict(round=13,experiment="B_catboost",description="Single seed 42 CatBoost component",
                    oof_auc=new[2][0],fit_seconds=sec_b,output_dir="outputs/s6e11_round13/B_catboost",
                    **{f"fold{i}_auc":new[2][i] for i in range(1,6)}))
            except Deadline as error:
                skipped.append(f"B/D2 incomplete: {error}")
        rows.append(dict(round=13,experiment="A_lightgbm_five_seed",description="Retuned five-seed component",
            oof_auc=light[2][0],fit_seconds=sec,output_dir="outputs/s6e11_round13/A_lightgbm_five_seed",
            **{f"fold{i}_auc":light[2][i] for i in range(1,6)}))
    eligible={n:(v,c,27,True) for n,(v,c) in variants.items() if c["passed"]}
    winner,reason=common.choose(eligible,y)
    for n,(v,c) in variants.items():
        row=dict(round=13,experiment=n,description="Nested LightGBM/CatBoost blend with zone",
            oof_auc=v[2][0],output_dir=f"outputs/s6e11_round13/{n}",submission_path="",
            delta_vs_champion=c["delta_auc"],ci_low=c["ci_low"],ci_high=c["ci_high"],
            folds_improved=c["folds_improved"],passed=c["passed"],bootstrap_mean=c["bootstrap_mean"],
            **{f"fold{i}_auc":v[2][i] for i in range(1,6)},**{f"fold{i}_delta":c["fold_deltas"][i-1] for i in range(1,6)})
        if n==winner:
            require(template.columns.tolist()==["id","is_fraud"],"Invalid template columns")
            p=OUT/n/"submission.csv"
            s=template.assign(is_fraud=template.id.map(pd.Series(v[1],index=te.id)))
            s.to_csv(p,index=False,mode="x")
            reread=pd.read_csv(p)
            require(reread.id.equals(template.id) and reread.id.is_unique and len(reread)==299984
                    and reread.columns.tolist()==["id","is_fraud"] and valid_probabilities(reread.is_fraud.to_numpy())
                    and np.allclose(reread.is_fraud,s.is_fraud,atol=2e-16,rtol=0)
                    and set(reread.nsmallest(16730,"is_fraud").id)==set(te.id[zt]),"Invalid submission")
            row["submission_path"]=f"{row['output_dir']}/submission.csv"
        rows.append(row)
    if not rows:
        rows.append(dict(round=13,experiment="A_search_only",description="Search completed; five-seed candidate unavailable",
                         output_dir="outputs/s6e11_round13/search"))
    pd.DataFrame(rows).to_csv(OUT/"summary.csv",index=False)
    history(rows)
    if winner:
        row=next(r for r in rows if r["experiment"]==winner)
        rule=Path("EXPERIMENT_RULES.md")
        text=rule.read_bytes()
        start=text.index("### 本地冠军".encode())
        stop=text.index("历史提交".encode(),start)
        old_block=text[start:stop]
        block=old_block.replace(b"| C1_zone |",f"| {winner} |".encode()).replace(
            b"| 0.949300 |",f"| {row['oof_auc']:.6f} |".encode()).replace(
            b"outputs/s6e11_round12/C1_zone/submission.csv",row["submission_path"].encode())
        require(block!=old_block and row["submission_path"].encode() in block,"Unexpected champion block")
        rule.write_bytes(text[:start]+block+text[stop:])
    common.write_json(OUT/"decision.json",dict(winner=winner,reason=reason,skipped=skipped,search=best,
                      A_comparison=analysis,elapsed_seconds=time.time()-started))
    print("Final",winner,skipped,flush=True)


if __name__=="__main__":
    main()

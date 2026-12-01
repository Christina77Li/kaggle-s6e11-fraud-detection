"""Train round11 feature groups and evaluate the archived-prediction candidates."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

import run_round5 as shared
from run_round10 import attributes, fit_trees
from train_catboost import RISKS, align
from train_lightgbm import DATA, OUTPUT as BASE, require, valid_probabilities


OUT = BASE.parent / "s6e11_round11"
OLD_CAT = BASE.parent / "s6e11_round2/catboost_4000"
OLD_LGB = BASE.parent / "s6e11_round2/lightgbm_tuned"
F1_DIR = BASE.parent / "s6e11_round10/C_digit_te"
CHAMPION = BASE.parent / "s6e11_round8/nested_weighted_blend_zone"
MATCHED = BASE.parent / "s6e11_round8/seed_average_nested_blend_zone"
MATCHED_SINGLE = BASE.parent / "s6e11_round6/lightgbm_seed_average"
SIX = ("amount_usd","hours_since_last_txn","distance_from_home_km","account_balance_usd",
       "velocity_score","merchant_risk_score")
SEEDS = (42,7,123,2024,31415)


def data():
    tr,te=(pd.read_csv(DATA/f"{key}.csv") for key in ("train","test"))
    raw,raw_te=(pd.read_csv(DATA/f"{key}.csv",dtype=str,keep_default_na=False,
                           usecols=["id",*SIX]) for key in ("train","test"))
    require(len(tr)==699960 and len(te)==299984 and tr.id.is_unique and te.id.is_unique
            and tr.id.astype(str).equals(raw.id) and te.id.astype(str).equals(raw_te.id),
            "Official CSV IDs differ")
    y=tr.is_fraud.to_numpy(dtype=np.int8)
    fold=align(pd.read_csv(BASE/"folds.csv"),tr.id,"fixed folds").fold.to_numpy()
    require(set(fold)==set(range(1,6)) and set(y)=={0,1},"Unexpected folds or labels")
    return tr,te,raw,raw_te,y,fold


def keys(parts):
    tr,te,_,_,y,fold=parts
    return tr.id,te.id,y,fold


def diagnostic(raw,y):
    p=attributes(raw.hours_since_last_txn)["frac_str"]
    g=pd.DataFrame(dict(frac_str=p,is_fraud=y)).groupby("frac_str").is_fraud.agg(rows="size",frauds="sum").reset_index()
    g["fraud_rate"]=g.frauds/g.rows
    g["last_digit"]=g.frac_str.str[-1]
    require(g.rows.sum()==len(y) and g.frauds.sum()==y.sum(),"Incorrect fraction counts")
    g.to_csv(OUT/"fraction_diagnostic.csv",index=False)
    for label,ascending in (("highest",False),("lowest",True)):
        g.sort_values(["fraud_rate","frac_str"],ascending=[ascending,True]).head(10).to_csv(
            OUT/f"fraction_{label}_10.csv",index=False)


def lgb_train(name, selected, native, parts, settings, seed):
    path=OUT/name
    if (path/"metrics.json").is_file():
        return shared.load_predictions(path,*keys(parts)),shared.read_json(path/"metrics.json")
    values,m=fit_trees(name,selected,*parts,settings,output=OUT,native_fields=native,seed=seed)
    shared.write_json(path/"metrics.json",m)
    return values,m


def screen(parts):
    require(not (OUT/"A_selection.json").exists(),"A already completed")
    OUT.mkdir(exist_ok=True)
    diagnostic(parts[2],parts[4])
    args=keys(parts)
    y=args[2]
    f1=shared.read_json(F1_DIR/"params.json")["selected"]
    require(len(f1)==3,"Unexpected F1 feature list")
    settings=shared.read_json(OLD_LGB/"params.json")
    a1=shared.load_predictions(F1_DIR,*args)
    require(f"{a1[2][0]:.6f}"=="0.948165","F1 AUC mismatch")
    definitions={"A1_F1":(f1,(),F1_DIR),"A2_F1_native":(f1,SIX,OUT/"A2_F1_native"),
                 "A3_native":([],SIX,OUT/"A3_native")}
    rows=[dict(experiment="A1_F1",oof_auc=a1[2][0],delta_auc=0.0,reused=True,source=F1_DIR.as_posix(),
               **{f"fold{i}_auc":a1[2][i] for i in range(1,6)})]
    eligible={}
    for name in ("A2_F1_native","A3_native"):
        selected,native,path=definitions[name]
        value,_=lgb_train(name,selected,native,parts,settings,42)
        compare=shared.bootstrap(value,a1,y,OUT,f"{name}_vs_A1")
        rows.append(dict(experiment=name,oof_auc=value[2][0],reused=False,source=path.as_posix(),**compare,
                         **{f"fold{i}_auc":value[2][i] for i in range(1,6)}))
        if compare["passed"]:
            eligible[name]=(value,compare,len(selected)+len(native),False)
    winner,reason=shared.choose(eligible,y)
    name=winner or "A1_F1"
    selected,native,path=definitions[name]
    cat_fields=list(dict.fromkeys([f for f,a in selected if a=="frac_str"]+list(native)))
    result=dict(winner=name,reason=reason if winner else "Neither alternative passed against A1.",
                target_encoded=selected,native_fields=list(native),cat_frac_fields=cat_fields,seed42_path=path.as_posix(),
                comparisons=rows)
    shared.write_json(OUT/"A_selection.json",result)
    pd.DataFrame(rows).to_csv(OUT/"A_summary.csv",index=False)
    print("A decision",name,cat_fields,flush=True)


def train_lgb(parts, selection):
    args=keys(parts)
    settings=shared.read_json(OLD_LGB/"params.json")
    raw_config=selection["target_encoded"],selection["native_fields"]
    seed42=Path(selection["seed42_path"])
    preds=[shared.load_predictions(seed42,*args)]
    metrics=[shared.read_json(seed42/"metrics.json")]
    for seed in SEEDS[1:]:
        p,m=lgb_train(f"B_lgb_seed_{seed}",*raw_config,parts,settings,seed)
        preds.append(p)
        metrics.append(m)
    p,q=[np.mean([v[i] for v in preds],axis=0) for i in (0,1)]
    value=p,q,shared.score(args[2],p,args[3])
    d=OUT/"B_lightgbm_five_seed"
    m=shared.save_predictions(d,value,*args,dict(seeds=SEEDS,feature_group=selection["winner"],
        model_params=settings["model_params"],early_stopping_rounds=settings["early_stopping_rounds"],
        target_encoded=raw_config[0],native_fields=raw_config[1],seed42_source=seed42.as_posix()),[])
    shared.write_json(d/"metrics.json",m|dict(
        seed_auc={str(s):v[2][0] for s,v in zip(SEEDS,preds)},
        best_iteration_by_seed={str(s):v["fold_best_iteration"] for s,v in zip(SEEDS,metrics)},
        fit_seconds_by_seed={str(s):v["fold_fit_seconds"] for s,v in zip(SEEDS,metrics)},
        new_training_seconds=sum(sum(m["fold_fit_seconds"]) for m in metrics[1:])))
    print("B five-seed LightGBM",value[2],flush=True)


def train_cat(parts, selection, *, output=None, archived_config=None):
    tr,te,raw,raw_te,y,fold=parts
    base=shared.read_json(OLD_CAT/"params.json")
    params=(archived_config or base)["model_params"]
    cats=base["categorical_features"][:]
    x,xt=tr[base["features"]].copy(),te[base["features"]].copy()
    for c in cats:
        x[c],xt[c]=x[c].astype(str),xt[c].astype(str)
    for c in RISKS:
        x[c],xt[c]=x[c].astype("int8"),xt[c].astype("int8")
    for field in selection["cat_frac_fields"]:
        col=f"{field}_frac_str_cat"
        cats.append(col)
        x[col],xt[col]=attributes(raw[field])["frac_str"],attributes(raw_te[field])["frac_str"]
    threads=params["thread_count"]
    test_pool=Pool(xt,cat_features=cats,thread_count=threads)
    p,q,details=np.full(len(y),np.nan),np.zeros(len(te)),[]
    for i in range(1,6):
        valid=fold==i
        a=Pool(x.loc[~valid],y[~valid],cat_features=cats,thread_count=threads)
        b=Pool(x.loc[valid],y[valid],cat_features=cats,thread_count=threads)
        model=CatBoostClassifier(**params)
        started=perf_counter()
        model.fit(a,eval_set=b)
        elapsed=perf_counter()-started
        best=model.get_best_iteration()+1
        require(best==model.tree_count_ and model.classes_.tolist()==[0,1],"Invalid fitted CatBoost")
        p[valid]=model.predict_proba(b,ntree_end=best,thread_count=threads)[:,1]
        q+=model.predict_proba(test_pool,ntree_end=best,thread_count=threads)[:,1]/5
        auc=roc_auc_score(y[valid],p[valid])
        require(abs(auc-model.get_best_score()["validation"]["AUC"])<1e-12,
                "CatBoost validation AUC mismatch")
        details.append(dict(best_iteration=best,fit_seconds=elapsed))
        print("B CatBoost",i,details[-1],flush=True)
    value=p,q,shared.score(y,p,fold)
    path=(OUT if output is None else output)/"B_catboost_new"
    m=shared.save_predictions(path,value,*keys(parts),dict(model_params=params,features=x.columns.tolist(),
        categorical_features=cats,single_seed=params["random_seed"],native_frac_fields=selection["cat_frac_fields"]),details)
    shared.write_json(path/"metrics.json",m)
    print("B CatBoost OOF",value[2],flush=True)
    return value,m


def zone(frame):
    m,v=frame.merchant_risk_score,frame.velocity_score
    clean=frame[["cvv_retry_count","prior_disputes",*RISKS]].eq(0).all(axis=1)
    return ((m<13.1)|((m<=20)&(v<=4.1))|
            (clean&(((m<=33.8)&(v<=4.1))|((m<=25)&(v<=6))))).to_numpy()


def adjust(p,z):
    first=pd.Series(p).rank(method="average",pct=True)
    second=(first-2*z).rank(method="average",pct=True).to_numpy()
    require(second[z].max()<second[~z].min(),"Zone ordering failed")
    return second


def judge(parts, selection, preliminary=False):
    require(not (OUT/"decision.json").exists(),"Round11 already judged")
    args=keys(parts)
    ids,test_ids,y,fold=args
    local=shared.load_predictions(CHAMPION,*args)
    matched=shared.load_predictions(MATCHED,*args)
    require(f"{local[2][0]:.6f}"=="0.947303","Champion AUC mismatch")
    light=shared.load_predictions(OUT/"B_lightgbm_five_seed",*args)
    old=shared.load_predictions(OLD_CAT,*args)
    new=shared.load_predictions(OUT/"B_catboost_new",*args) if not preliminary else None
    z,zt=zone(parts[0]),zone(parts[1])
    require(z.sum()==39149 and zt.sum()==16730 and y[z].sum()==0,"Zone did not reproduce")
    original_single=shared.load_predictions(MATCHED_SINGLE,*args)
    match_p,match_q=adjust(original_single[0],z),adjust(original_single[1],zt)
    matched_single=match_p,match_q,shared.score(y,match_p,fold)
    grid=shared.read_json(BASE.parent/"s6e11_round3/nested_weighted_blend/params.json")["grid"]
    shared.OUTPUT=OUT
    variants={}
    plans=[("B1_lightgbm_zone",None),("B2_old_cat_zone",old)]
    if new is not None:
        plans.append(("B3_new_cat_zone",new))
    for name,cat in plans:
        record=OUT/name/"metrics.json"
        if record.exists():
            metrics=shared.read_json(record)
            value=shared.load_predictions(OUT/name,*args)
            variants[name]=(value,metrics,metrics["local_comparison"])
            continue
        if cat is None:
            p,q=light[:2]
            params=dict(lightgbm="B_lightgbm_five_seed")
            weights=None
        else:
            blend,chosen,w,weights=shared.nested(light,cat,y,fold,grid)
            p,q=blend[:2]
            params=dict(grid=grid,weights_lgb_by_fold=chosen,test_weight_lgb=w,test_weight_cat=1-w,
                       lightgbm="B_lightgbm_five_seed",catboost=str(OLD_CAT if cat is old else OUT/"B_catboost_new"))
        p,q=adjust(p,z),adjust(q,zt)
        value=p,q,shared.score(y,p,fold)
        d=OUT/name
        metrics=shared.save_predictions(d,value,*args,params|dict(zone_source="round8",feature_group=selection["winner"]),[])
        if weights is not None:
            pd.DataFrame(weights).to_csv(d/"nested_weights.csv",index=False)
        original=shared.bootstrap(value,local,y,OUT,f"{name}_vs_local")
        matched_reference,matched_path=(matched_single,MATCHED_SINGLE) if cat is None else (matched,MATCHED)
        equal_seed=shared.bootstrap(value,matched_reference,y,OUT,f"{name}_vs_matched_seeds")
        metrics=metrics|dict(local_comparison=original,matched_seed_comparison=equal_seed,
                             matched_seed_baseline=str(matched_path),matched_seed_baseline_auc=matched_reference[2][0])
        shared.write_json(record,metrics)
        variants[name]=(value,metrics,original)
    if preliminary:
        return
    eligible={n:(p,r,len(selection["target_encoded"])+len(selection["native_fields"]),not n.startswith("B1"))
              for n,(p,m,r) in variants.items() if r["passed"] and m["matched_seed_comparison"]["passed"]}
    disagreement=[n for n,(_,m,r) in variants.items() if r["passed"]!=m["matched_seed_comparison"]["passed"]]
    if disagreement:
        winner,reason=None,"Formal and matched-seed judgments disagree; user decision required."
    else:
        winner,reason=shared.choose(eligible,y)
    template=pd.read_csv(DATA/"sample_submission.csv")
    require(template.columns.tolist()==["id","is_fraud"] and template.id.is_unique and len(template)==299984
            and set(template.id)==set(test_ids),"Invalid submission template")
    rows=[]
    for n,(val,metrics,res) in variants.items():
        equal_seed=metrics["matched_seed_comparison"]
        row=dict(round=11,experiment=n,description=f"{selection['winner']}; local and matched-seed gates",
                 oof_auc=val[2][0],delta_vs_champion=metrics["local_comparison"]["delta_auc"],
                 ci_low=res["ci_low"],ci_high=res["ci_high"],folds_improved=res["folds_improved"],
                 passed=n in eligible,formal_passed=res["passed"],
                 bootstrap_mean=res["bootstrap_mean"],edge_pass=res["edge_pass"],
                 matched_seed_delta=equal_seed["delta_auc"],matched_seed_ci_low=equal_seed["ci_low"],
                 matched_seed_ci_high=equal_seed["ci_high"],matched_seed_folds_improved=equal_seed["folds_improved"],
                 matched_seed_passed=equal_seed["passed"],both_passed=n in eligible,
                 below_seed_spread=0<res["delta_auc"]<.000220,selected=n==winner,
                 output_dir=f"outputs/s6e11_round11/{n}",submission_path="")
        row.update({f"fold{i}_auc":val[2][i] for i in range(1,6)})
        row.update({f"fold{i}_delta":res["fold_deltas"][i-1] for i in range(1,6)})
        if n==winner:
            path=OUT/n/"submission.csv"
            s=template.assign(is_fraud=template.id.map(pd.Series(val[1],index=test_ids)))
            s.to_csv(path,index=False)
            checked=pd.read_csv(path)
            require(checked.columns.tolist()==["id","is_fraud"] and checked.id.equals(template.id)
                    and checked.id.is_unique and valid_probabilities(checked.is_fraud.to_numpy())
                    and np.allclose(checked.is_fraud,s.is_fraud,atol=2e-16,rtol=0)
                    and set(checked.nsmallest(16730,"is_fraud").id)==set(test_ids[zt]),"Invalid submission")
            row["submission_path"]=f"{row['output_dir']}/submission.csv"
        shared.write_json(OUT/n/"metrics.json",metrics|dict(selected=n==winner))
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"summary.csv",index=False)
    hist=shared.HISTORY
    with hist.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        columns=reader.fieldnames
        prev=list(reader)
    require(not any(r["round"]=="11" for r in prev),"Round11 already recorded")
    archived=[dict(round=11,experiment=r["experiment"],description="Seed 42 feature-group screening; no champion gate",
                    oof_auc=r["oof_auc"],output_dir=r["source"],**{f"fold{i}_auc":r[f"fold{i}_auc"] for i in range(1,6)})
              for r in selection["comparisons"]]
    for name, component in (("B_lightgbm_five_seed",light),("B_catboost_new",new)):
        archived.append(dict(round=11,experiment=name,description="Unadjusted ensemble component; no champion gate",
                             oof_auc=component[2][0],output_dir=f"outputs/s6e11_round11/{name}",
                             **{f"fold{i}_auc":component[2][i] for i in range(1,6)}))
    temp=hist.with_suffix(".round11.tmp")
    with temp.open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(prev+archived+rows)
    temp.replace(hist)
    if winner:
        row=next(r for r in rows if r["experiment"]==winner)
        rules=Path("EXPERIMENT_RULES.md")
        text=rules.read_bytes()
        start=text.index("### 本地冠军".encode())
        end=text.index("历史提交".encode(),start)
        block=text[start:end]
        for a,b in (("| nested_weighted_blend_zone |",f"| {winner} |"),
                    ("| 0.947303 |",f"| {row['oof_auc']:.6f} |"),
                    ("outputs/s6e11_round8/nested_weighted_blend_zone/submission.csv",row["submission_path"])):
            require(a.encode() in block,"Unexpected champion record")
            block=block.replace(a.encode(),b.encode(),1)
        rules.write_bytes(text[:start]+block+text[end:])
    shared.write_json(OUT/"decision.json",dict(winner=winner,reason=reason,reference="local_with_matched_gate",
        disagreement=disagreement,
        feature_group=selection["winner"],catboost_single_model_auc=new[2][0],zone_test_rows=int(zt.sum())))
    print("Decision",winner,reason,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("screen","light","cat","preliminary","judge"))
    args=parser.parse_args()
    shared.OUTPUT=OUT
    parts=data()
    if args.stage=="screen":
        screen(parts)
        return
    selection=shared.read_json(OUT/"A_selection.json")
    if args.stage=="light":
        train_lgb(parts,selection)
    elif args.stage=="cat":
        train_cat(parts,selection)
    else:
        judge(parts,selection,preliminary=args.stage=="preliminary")


if __name__=="__main__":
    main()

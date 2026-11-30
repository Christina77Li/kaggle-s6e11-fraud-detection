"""Test expanded target-encoded feature groups and conditionally promote a blend."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

import run_round5 as shared
from run_round10 import attributes, fit_trees
from run_round11 import OLD_LGB, F1_DIR, SEEDS, adjust, zone
from train_catboost import align
from train_lightgbm import DATA, OUTPUT as BASE, require, valid_probabilities


OUT = BASE.parent / "s6e11_round12"
ROUND10 = BASE.parent / "s6e11_round10"
ROUND11 = BASE.parent / "s6e11_round11"
CHAMPION = ROUND11 / "B3_new_cat_zone"
A1_ADDITIONS = [
    ("distance_from_home_km", "frac_str"), ("amount_usd", "exact_value"),
    ("account_balance_usd", "exact_value"), ("account_balance_usd", "frac_str"),
]


def feature_plan(raw, test):
    f1 = [tuple(pair) for pair in shared.read_json(F1_DIR/"params.json")["selected"]]
    tables = [pd.read_csv(ROUND10/name) for name in ("A_digit_attributes.csv","B_exact_values.csv")]
    positives = pd.concat(tables).query("conditional_delta > 0").sort_values(
        ["conditional_delta","field","attribute"],ascending=[False,True,True])
    values = {}
    kept, removed = [], []
    a1 = f1+A1_ADDITIONS
    for pair in a1+list(zip(positives.field,positives.attribute)):
        if pair in values:
            continue
        field, attr = pair
        strings = pd.concat([raw[field],test[field]],ignore_index=True)
        categories = strings if attr=="exact_value" else attributes(strings)[attr]
        codes, levels = pd.factorize(categories)
        require((codes>=0).all(),f"Missing category: {pair}")
        # Factorization canonicalizes the row partition, even when category labels differ.
        values[pair] = len(levels),codes.astype(np.int32)
        equivalent = next((k for k in kept if values[k][0]==len(levels)
                           and np.array_equal(values[k][1],values[pair][1])),None)
        if equivalent is None:
            kept.append(pair)
        else:
            removed.append(dict(removed=pair,equivalent_to=equivalent))
    require(kept[:len(a1)]==a1,"F1/A1 contains an unexpected duplicate")
    return f1,a1,kept,removed


def train(name, chosen, data, settings, seed=42):
    pred,m=fit_trees(name,chosen,*data,settings,output=OUT,seed=seed)
    shared.write_json(OUT/name/"metrics.json",m)
    return pred,m


def result_row(name,pred,metrics,comparison=None):
    row=dict(round=12,experiment=name,oof_auc=pred[2][0],output_dir=f"outputs/s6e11_round12/{name}",
             fit_seconds=metrics.get("total_fit_seconds"))
    row.update({f"fold{i}_auc":pred[2][i] for i in range(1,6)})
    return row|(comparison or {})


def update_history(rows):
    hist=shared.HISTORY
    with hist.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        columns=reader.fieldnames
        previous=list(reader)
    require(not any(r["round"]=="12" for r in previous),"Round12 already recorded")
    temp=hist.with_suffix(".round12.tmp")
    with temp.open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(previous+rows)
    temp.replace(hist)


def update_champion(row):
    path=Path("EXPERIMENT_RULES.md")
    text=path.read_bytes()
    start=text.index("### 本地冠军".encode())
    end=text.index("历史提交".encode(),start)
    block=text[start:end]
    for old,new in (("| B3_new_cat_zone |","| C1_zone |"),
                    ("| 0.948439 |",f"| {row['oof_auc']:.6f} |"),
                    ("outputs/s6e11_round11/B3_new_cat_zone/submission.csv",row["submission_path"])):
        require(old.encode() in block,"Unexpected champion record")
        block=block.replace(old.encode(),new.encode(),1)
    path.write_bytes(text[:start]+block+text[end:])


def main():
    require(not OUT.exists(),"Round12 output directory already exists")
    raw,raw_test=(pd.read_csv(DATA/f"{n}.csv",dtype=str,keep_default_na=False,
                            usecols=["id",*shared.NUMERIC]) for n in ("train","test"))
    tr,te,template=(pd.read_csv(DATA/f"{n}.csv") for n in ("train","test","sample_submission"))
    require(len(tr)==699960 and len(te)==len(template)==299984 and all(x.id.is_unique for x in (tr,te,template))
            and set(te.id)==set(template.id) and template.columns.tolist()==["id","is_fraud"]
            and tr.id.astype(str).equals(raw.id) and te.id.astype(str).equals(raw_test.id),"Invalid official IDs")
    y=tr.is_fraud.to_numpy(dtype=np.int8)
    fold=align(pd.read_csv(BASE/"folds.csv"),tr.id,"fixed folds").fold.to_numpy()
    require(set(fold)==set(range(1,6)) and set(y)=={0,1},"Invalid folds or labels")
    data=tr,te,raw,raw_test,y,fold
    args=tr.id,te.id,y,fold
    settings=shared.read_json(OLD_LGB/"params.json")
    require(settings["model_params"]["random_state"]==42,"Unexpected seed")
    f1,a1,a2,removed=feature_plan(raw,raw_test)
    OUT.mkdir()
    shared.write_json(OUT/"feature_plan.json",dict(F1=f1,A1=a1,A2=a2,A1_additions=A1_ADDITIONS,
        A2_additions=a2[len(a1):],equivalent_removed=removed,
        equivalence="identical category partition on raw train and test strings; no labels used"))
    print("Feature counts F1/A1/A2",len(f1),len(a1),len(a2),"equivalent",removed,flush=True)
    base=shared.load_predictions(F1_DIR,*args)
    require(f"{base[2][0]:.6f}"=="0.948165","F1 AUC mismatch")
    pa,ma=train("A1",a1,data,settings)
    pb,mb=train("A2",a2,data,settings)
    ca=shared.bootstrap(pa,base,y,OUT,"A1_vs_A0")
    cb=shared.bootstrap(pb,base,y,OUT,"A2_vs_A0")
    cab=shared.bootstrap(pb,pa,y,OUT,"A2_vs_A1")
    if cb["passed"] and cab["passed"]:
        label,chosen,pred="A2",a2,pb
    elif ca["passed"]:
        label,chosen,pred="A1",a1,pa
    else:
        label,chosen,pred="A0",f1,base
    rows=[result_row("A0",base,{},dict(output_dir="outputs/s6e11_round10/C_digit_te",reused=True)),
          result_row("A1",pa,ma,ca),result_row("A2",pb,mb,cb)]
    for row in rows:
        row["description"]="Seed 42 feature screening versus F1"
    pd.DataFrame(rows).to_csv(OUT/"A_summary.csv",index=False)
    shared.write_json(OUT/"A_selection.json",dict(winner=label,features=chosen,comparisons=rows,A2_vs_A1=cab))
    print("A selection",label,flush=True)
    final=None
    if label!="A0":
        added=[pair for pair in chosen if pair not in f1]
        ablations=[]
        for field in sorted({field for field,_ in added}):
            subset=[pair for pair in chosen if pair in f1 or pair[0]!=field]
            name=f"A_without_{field}_new_encodings"
            p,m=train(name,subset,data,settings)
            row=result_row(name,p,m,dict(
                delta_vs_full=p[2][0]-pred[2][0],delta_vs_A0=p[2][0]-base[2][0],
                description=f"Ablation of added {field} target encodings"))
            ablations.append(row)
        pd.DataFrame(ablations).to_csv(OUT/"ablation.csv",index=False)
        rows.extend(ablations)
        seed_predictions=[pred]
        seed_metrics=[ma if label=="A1" else mb]
        for seed in SEEDS[1:]:
            p,m=train(f"B_seed_{seed}",chosen,data,settings,seed)
            seed_predictions.append(p)
            seed_metrics.append(m)
        p,q=[np.mean([pred[i] for pred in seed_predictions],axis=0) for i in (0,1)]
        light=p,q,shared.score(y,p,fold)
        ml=shared.save_predictions(OUT/"B_lightgbm_five_seed",light,*args,dict(
            features=chosen,seeds=SEEDS,seed42_source=label,model_params=settings["model_params"],
            early_stopping_rounds=settings["early_stopping_rounds"]),[])
        ml.update(seed_auc={str(s):v[2][0] for s,v in zip(SEEDS,seed_predictions)},
                  fold_fit_seconds_by_seed={str(s):v["fold_fit_seconds"] for s,v in zip(SEEDS,seed_metrics)},
                  best_iteration_by_seed={str(s):v["fold_best_iteration"] for s,v in zip(SEEDS,seed_metrics)},
                  new_training_seconds=sum(v["total_fit_seconds"] for v in seed_metrics[1:]))
        shared.write_json(OUT/"B_lightgbm_five_seed/metrics.json",ml)
        cat=shared.load_predictions(ROUND11/"B_catboost_new",*args)
        incumbent=shared.load_predictions(CHAMPION,*args)
        require(f"{incumbent[2][0]:.6f}"=="0.948439","Champion AUC mismatch")
        grid=shared.read_json(CHAMPION/"params.json")["grid"]
        blend,weights,w,detail=shared.nested(light,cat,y,fold,grid)
        z,zt=zone(tr),zone(te)
        require(z.sum()==39149 and zt.sum()==16730 and y[z].sum()==0,"Zone mismatch")
        p,q=adjust(blend[0],z),adjust(blend[1],zt)
        c=p,q,shared.score(y,p,fold)
        comp=shared.bootstrap(c,incumbent,y,OUT,"C1_vs_champion")
        d=OUT/"C1_zone"
        m=shared.save_predictions(d,c,*args,dict(selection=label,component_lightgbm="B_lightgbm_five_seed",
            component_catboost="outputs/s6e11_round11/B_catboost_new",catboost_seed=42,grid=grid,
            weights_lgb_by_fold=weights,test_weight_lgb=w,test_weight_catboost=1-w,zone_source="round8"),[])
        shared.write_json(d/"metrics.json",m|dict(champion_comparison=comp,zone_test_rows=int(zt.sum())))
        pd.DataFrame(detail).to_csv(d/"nested_weights.csv",index=False)
        row=result_row("C1_zone",c,m,comp|dict(delta_vs_champion=comp["delta_auc"],
                       description="Matched five-seed nested CatBoost blend with zone"))
        if comp["passed"]:
            path=d/"submission.csv"
            s=template.assign(is_fraud=template.id.map(pd.Series(q,index=te.id)))
            s.to_csv(path,index=False)
            saved=pd.read_csv(path)
            require(saved.columns.tolist()==["id","is_fraud"] and saved.id.equals(template.id)
                    and saved.id.is_unique and valid_probabilities(saved.is_fraud.to_numpy())
                    and np.allclose(saved.is_fraud,s.is_fraud,atol=2e-16,rtol=0)
                    and set(saved.nsmallest(16730,"is_fraud").id)==set(te.id[zt]),"Invalid submission")
            row["submission_path"]="outputs/s6e11_round12/C1_zone/submission.csv"
            final=row
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"summary.csv",index=False)
    # Formal champion fields are reserved for C1, not A-stage feature screening.
    update_history([{k:v for k,v in row.items() if row["experiment"]=="C1_zone" or k not in
                     {"ci_low","ci_high","passed","folds_improved","delta_vs_champion"}} for row in rows])
    if final:
        update_champion(final)
    shared.write_json(OUT/"decision.json",dict(F_star_star=label,B_executed=label!="A0",
        new_champion=final["experiment"] if final else None))
    print("Final",label,final,flush=True)


if __name__=="__main__":
    main()

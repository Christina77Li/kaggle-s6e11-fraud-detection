# Kaggle Playground S6E11: Credit Card Fraud Detection

**English** | [日本語](README_ja.md) | [中文](README_zh.md)

A personal project for [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11) (credit card fraud, scored by ROC AUC). Final private leaderboard score: **0.94662**.

![CV, public and private scores across six submissions](assets/score_progression.png)

**Key takeaways**

1. **Every decision was made on cross-validation.** All changes were judged on one fixed 5-fold split with a paired bootstrap test, never on the public leaderboard. Across all six submissions, CV and the public score moved in the same direction.
2. **The main gain came from finding a signal in the data, not from tuning.** Comparing my models with public models on the same folds showed that the gap was in the features. The digits of numeric values (their decimal part and their exact value) turned out to carry a label signal left by the synthetic data generator. On a single LightGBM model, these features added about +0.0017 OOF AUC in total (+0.001009 in round 10 and +0.000713 in round 12).
3. **I would not use that signal in a real system.** It can only exist in data generated after the labels are known. A real system scores a transaction before anyone knows whether it is fraud, so the signal cannot exist there. I used it for the competition only; the model in my backend project does not.

**My role:** Codex ran the experiment code. I was responsible for the validation design, the decision rules (written in `EXPERIMENT_RULES.md`), the direction of each round and the choice of final submissions. See [How I worked](#how-i-worked).

| Version | Description | OOF AUC | Public LB | Private LB |
| --- | --- | ---: | ---: | ---: |
| LightGBM baseline | 24 raw features, default parameters | 0.945522 | — | — |
| `nested_weighted_blend_zone` | Tuned LightGBM + CatBoost blend + zero-fraud zones, **no digit features** (final hedge) | 0.947303 | 0.94752 | 0.94410 |
| **`C1_zone`** | Previous row + 27 digit-based encodings (**final score**) | **0.949300** | **0.94951** | **0.94662** |

The gap between the two final submissions was +0.00200 on OOF, +0.00199 on public and +0.00252 on private. The digit features held up on private data that was never used for any decision.

## Repository layout

| Path | Contents |
| --- | --- |
| `reproduce_c1.py` | **Entry point**: rebuilds the final submission C1 (see [Reproducing the result](#reproducing-the-result)) |
| `train_lightgbm.py` | Round 1: baseline LightGBM and the fixed folds; also shared data loading and checks |
| `train_catboost.py` | Rounds 1–2: CatBoost models and the first blends; also shared ID alignment |
| `run_s6e11_experiments.py` | Round 2: LightGBM tuning with Optuna and follow-up experiments |
| `run_round5.py` … `run_round13.py` | One script each for rounds 5, 6, 7, 10, 11, 12 and 13. `run_round5.py`, `run_round10.py` and `run_round11.py` also provide shared functions (bootstrap, nested blending, target encoding, CatBoost training, zero-fraud zones) |
| `EXPERIMENT_RULES.md` | Experiment rules: folds, decision criteria, output format, things not allowed |
| `outputs/experiments_v2.csv` | Log of all experiments (OOF, per-fold AUC, confidence intervals, submissions) |
| `outputs/lightgbm_baseline/folds.csv` | The fixed fold assignment for every training row |
| `outputs/s6e11_round*/` | Parameters and metrics for each round (prediction files are on the Releases page) |
| `assets/` | Figures used in this README |
| `data/raw/` | Competition data; download it from Kaggle (not included) |

Rounds 3, 4, 8 and 9 were run as one-off scripts in an interactive session and were not saved as files. Their results are recorded in `outputs/`.

Suggested reading order: this README → `EXPERIMENT_RULES.md` → `outputs/experiments_v2.csv` → `reproduce_c1.py`.

## 1. Task

- Predict whether a transaction is fraudulent (`is_fraud`) and submit a fraud probability for each test ID.
- The metric is ROC AUC, which depends only on the ranking of predictions, not on whether they are calibrated.
- The test set is split into a public part (about 60,000 rows) and a private part. Only the public score is visible before the competition ends.

## 2. The data, and what it decided

| Item | Details |
| --- | --- |
| Training set | 699,960 rows, 11,689 frauds (1.67%) |
| Test set | 299,984 rows |
| Features | 24: 6 categorical (including `day_of_week`), 18 numeric or boolean |
| Missing values and duplicates | None |
| Categorical values | Identical in train and test; at most 12 values per feature |
| Not available | No dates or timestamps; no customer, card or merchant IDs |

These properties shaped the later choices:

- **Validation had to be a stratified random split.** Without timestamps there is no time-based split, and without entity IDs there is no group split by customer.
- **No dimensionality reduction.** 24 features is not many for tree models, and PCA would blur the thresholds that trees rely on.
- **No oversampling or class weights.** AUC depends only on ranking, and resampling does not improve ranking.
- **Check for leakage.** Among the six risk flags, the one with the highest fraud rate (`ip_country_mismatch=True`) is only 16.5% fraud, so no feature is a near-copy of the label.

Adversarial validation later confirmed that the training and test sets come from the same distribution: a model trained to tell them apart scored an AUC of 0.502, about the same as guessing.

## 3. Model choice

- **LightGBM (main model):** gradient-boosted trees are the standard first choice for medium-sized tabular data with mixed numeric and categorical features. It is also fast, which makes it a good baseline for every comparison.
- **CatBoost (for blending):** it builds trees differently (symmetric trees) and handles categorical features differently (ordered target statistics), so it makes different mistakes. On its own it was no better than LightGBM, but the rank correlation between their OOF predictions was only about 0.96, so blending helped.
- Logistic regression served only as an early reference. XGBoost was tested without tuning, scored lower and was not used in the final solution.

## 4. Validation setup

- **Fixed folds:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, with each row's fold saved to `folds.csv`. Every model reads this file, so all comparisons use exactly the same rows.
- **Out-of-fold (OOF) predictions:** each training row is predicted by a model that never saw it. The main metric is the AUC over all OOF predictions pooled together; per-fold AUCs are reported alongside it.
- **Early stopping** uses the AUC on each fold's own validation part.
- **Test predictions** are the average of the five fold models' predictions.
- **All preprocessing and encodings are fitted on the training folds only,** so no validation information leaks into training.

## 5. Deciding what counts as a real improvement

Late in the project, most changes moved AUC by about 0.0001, which is the same size as the noise. The core of this project was therefore deciding, in advance, what counts as a real improvement. The final rules are:

1. Compare the new version with the current best on **the same rows**.
2. Run a **stratified paired bootstrap**: resample the rows 1,000 times with replacement (frauds and non-frauds separately) and score both models on each resample. The **lower bound** of the 95% confidence interval of the difference must be **above zero**.
3. Report how many of the five folds improved, as a consistency check.
4. If several candidates pass, compare them with each other. If none is significantly better, choose by: higher lower bound against the current best, then more folds improved, then the simpler solution.
5. When comparing LightGBM models, both sides use the average of the same five random seeds.

These rules were not set on day one. Each one was added after a specific problem appeared:

| Stage | Earlier rule | Problem found | Change |
| --- | --- | --- | --- |
| Rounds 1–2 | OOF gain ≥ 0.0005 and at least 4 of 5 folds improved | A rule of thumb with no statistical basis; real gains later in the project were all smaller than 0.0005; it had only been applied to blends | Switched to a paired bootstrap, applied to every candidate |
| Round 3 | Among passing candidates, pick the highest OOF | Two passing candidates differed by only 0.00004, and the one chosen had a lower bound of just +0.000001; comparing 10 candidates at once also inflates false positives | Compare passing candidates with each other (from round 4) |
| Round 6 | — | Retraining the same model with different seeds changed OOF by up to 0.000220, more than many "gains"; the bootstrap does not capture this variation | Both sides use five-seed averages (from round 7) |

All rules live in `EXPERIMENT_RULES.md`, which every round starts by reading.

## 6. Experiments

The project ran 13 rounds and made six submissions, in four stages. Every experiment is logged in `outputs/experiments_v2.csv`, and each round's parameters and metrics are under `outputs/s6e11_round*/`.

### Stage 1: Baseline and decision rules (rounds 1–4)

| Round | Goal | Result | Conclusion |
| --- | --- | --- | --- |
| 1 | LightGBM baseline; blend with CatBoost | Baseline 0.945522; CatBoost 0.945610 (all five folds hit the 700-iteration cap); 50/50 blend 0.946391 | The blend improved all five folds and became submission 1 (public 0.94681). Rank averaging made no difference |
| 2 | Tune LightGBM (Optuna, searching on folds 1–3 only); raise CatBoost's iteration cap | Tuned LightGBM 0.947156 (+0.001634, the largest single gain in the project); blend 0.947037 | Submission 2 (public 0.94740). A risk-flag count feature (+0.000097) was unstable and dropped |
| 3 | Check tuning for selection bias; choose blend weights with nested CV | Folds 4–5, which were not used for tuning, improved even more (+0.001855 vs +0.001368); nested weighted blend 0.947214, weights stable at 82% / 18% | The tuning gain is real; when two models differ a lot in strength, weighted beats equal blending |
| 4 | Re-select the best model under the revised rules | The nested weighted blend won | Submission 3 (public 0.94744) |

### Stage 2: Hitting a plateau (rounds 5–7)

| Round | Goal | Result | Conclusion |
| --- | --- | --- | --- |
| 5 | New features: frequency encoding, amount ratios | Frequency encoding +0.000013 (not significant); ratios −0.000178 (significantly worse) | Further features derived from the raw values were unlikely to add new information |
| 6 | Average LightGBM over five seeds | OOF varied by up to 0.000220 across seeds, and the original seed (42) happened to score highest; the averaged version did not beat the current best | Many small gains were within seed noise, so the rules were updated |
| 7 | Adversarial validation | AUC 0.502 | Train and test match, so local CV can be trusted |

### Stage 3: Finding the signal (rounds 8–12)

| Round | Goal | Result | Conclusion |
| --- | --- | --- | --- |
| 8 | Test the "zero-fraud zone" rule from a public notebook | 39,149 training rows with zero frauds; ranking them last gave +0.000089 (CI [+0.000079, +0.000101]) | Adopted, with a caveat: the thresholds came from someone else and were found on all training labels, so the gain may be optimistic |
| 9 | A public LightGBM scored about 0.004 higher than mine on every fold of the same split, which pointed to the features. I built digit-based attributes and screened them | No signal found | The screening method was flawed (see [Limitations](#10-limitations-and-what-i-would-change)) |
| 10 | Redesign the screening and add target encoding of exact values | The decimal part and the exact value of `hours_since_last_txn` carried signal; three encodings added +0.001009 to LightGBM (CI [+0.000686, +0.001354], 5/5 folds) | Signal found; about 90% of the gain came from this one field |
| 11 | Try another encoding; build a full candidate | Decimal parts as native LightGBM categories: −0.0041. As native CatBoost categories: +0.000683. New best: 0.948439 | The same information can help or hurt depending on how it is encoded. Submission 4 (public 0.94888) |
| 12 | Combine the digit attributes that were weak on their own | 27 encodings in total, +0.000713 over round 10; new best: 0.949300 | I had predicted this would not be significant, and I was wrong. Submission 5 (public 0.94951) |

### Stage 4: Wrapping up (round 13)

| Round | Goal | Result | Conclusion |
| --- | --- | --- | --- |
| 13 | Retune LightGBM with the new features; add more categorical features to CatBoost | +0.000022 and +0.000001 over the current best; both intervals crossed zero | Kept the current best. Also submitted the hedge without digit features (public 0.94752) |

## 7. Choosing the final submissions

- **Choose by CV, not by the public score.** The public part has only about 60,000 rows, and its noise is larger than the late-stage improvements.
- **Make the two final picks different.** The private score counts the better of the two, so I picked the best model (with digit features) and a hedge without them. If the digit features had failed on private data, the hedge would have limited the damage.
- The best model won and the hedge was not needed, which is what CV predicted.

## 8. Results and analysis

### Why the decimal digits predict fraud

Across the 100 possible decimal values of `hours_since_last_txn`, the fraud rate ranges from 0.68% to 2.95%. Each value has thousands of rows, so this is not small-sample noise, yet there is no visible pattern such as "values ending in 5". In real transactions this would mean nothing: the ".77" in "9.77 hours since the last transaction" has no connection to fraud. The most likely explanation is that the generator that produced the competition data left label-related traces in the digits.

### Why I would not use it in a real system

The competition data was generated **after the labels were known**, so the labels could leave traces in the numbers. A real system scores a transaction before anyone knows whether it is fraud; the label only appears later, after a complaint, a chargeback or an investigation. Since **the label does not exist at scoring time**, this kind of signal cannot exist either.

Using these features was the right call for the competition, where the goal is to score well on data from the same generator. A system that handles real transactions should not use them. In the backend project I am building, the model uses only the 24 raw features, and the zero-fraud zones become a configurable rule layer.

### Private scores were about 0.003 below CV

Both final submissions scored about 0.003 lower on private than on CV, by similar amounts. If one version were overfitting, it would usually be the only one to drop. The 2nd-, 7th- and 10th-place solutions also scored 0.0028–0.0033 below their CV on private, which suggests the private data is simply harder rather than that any model overfit.

## 9. Comparison with top solutions

After the competition, I read the write-ups from the 2nd, 7th and 10th places.

| Aspect | Top solutions | This project |
| --- | --- | --- |
| Digit features | 2nd place: target encoding of exact values and of each digit, computed inside training folds only; their most useful features | Same approach |
| Validation | All three used the same split (StratifiedKFold, seed 42); 2nd place required at least 4/5 folds improved, a positive bootstrap and a test plan written before each run | Nearly identical |
| Models and blending | Stacks of 200–400 models, mostly public OOF predictions on the same folds, combined with regularized logistic regression | Only two models; the largest gap |
| Best single model | 2nd place: a GLM with small trees correcting its errors (0.9513) | LightGBM, about 0.9489 |
| What failed on private | Models tuned to the public score; hill-climbing model selection on OOF; automatic feature generation | Never chose anything by the public score |

The 2nd-place author described a warning case from his own work: a stack that included public models tuned to the public leaderboard was his best public submission (0.95425) and his worst late private one (0.94859). This matches the rule I followed throughout: a public score can be a reference, but not a direction.

## 10. Limitations, and what I would change

- **Only two models in the final blend.** The top solutions suggest that many different models, including weak ones, likely account for about half of the gap. Next time I would stack with logistic regression early and include public OOF predictions made on the same folds.
- **The zero-fraud zones were wide and never tested on held-out data.** The 2nd-place author found that wider zones did not hold up when the thresholds were chosen on training folds and checked on validation folds. That is the test I should have run.
- **My first search for the digit signal (round 9) used the wrong screening method.** I picked candidates by how well each one predicted fraud on its own. Most of the winners were just strong fields written another way: the first digit of the merchant risk score, for example, is a rough bucket of the risk score, which the model already had. The right question is how much a candidate adds beyond what the model already knows. Screening that way in round 10 found the signal. (Two smaller fixes went in at the same time: attributes with only two values were no longer excluded, and attributes with many values were no longer cut to their 50 most common values.)
- **The features were selected on the same OOF predictions used to evaluate them,** so the measured gain may be slightly optimistic.
- **A process slip:** the rules file was once overwritten by an older version and was recovered from git. Since then, every round ends with a commit.

## 11. Lessons that transfer

1. **Fix the validation before running any experiment.** Local validation should mirror how the test set was split, and the folds should never change.
2. **Define a real improvement in advance and apply it to every candidate.** When a rule turns out to be flawed, fix the rule, not the conclusion.
3. **Separate the sources of noise.** The bootstrap measures uncertainty from the evaluation data; seed variation measures uncertainty from training. Both matter.
4. **Find where the gap comes from before deciding what to do.** Comparing on the same folds shows whether the problem is features, models or blending, instead of tuning by default.
5. **A higher score is not the same as a more correct model.** Ask three questions: can the effect be explained in business terms, will it hold on new data, and could it justify a decision?
6. **Use the leaderboard as a check, not as a target.**

## 12. How I worked, reproducing the result, and credits

### How I worked

Codex, an AI coding assistant, ran the experiment code. A second AI assistant (Claude) reviewed each round's report and helped design the next round. I set the rules, judged the results and made the decisions. The fixed rules are in `EXPERIMENT_RULES.md`, every experiment is logged in `outputs/experiments_v2.csv`, and each round ends with a git commit.

### Reproducing the result

The competition data is not included. Download `train.csv`, `test.csv` and `sample_submission.csv` from the [competition page](https://www.kaggle.com/competitions/playground-series-s6e11/data) into `data/raw/`. Training labels are read from this `train.csv`; the prediction files on the Releases page contain no labels.

Tested with Python 3.14 on Windows.

```bash
pip install -r requirements.txt

# Option 1: rebuild the submission from saved predictions (about 3 seconds)
# First download c1_predictions.zip from Releases and unzip it at the repository root:
# https://github.com/Christina77Li/kaggle-s6e11-fraud-detection/releases/download/v1.0/c1_predictions.zip
python reproduce_c1.py --from-predictions

# Option 2: retrain from scratch (about 1 hour: five-seed LightGBM ~12 min, CatBoost ~46 min)
python reproduce_c1.py --full --check-only   # check data, folds and configuration first
python -u reproduce_c1.py --full
```

- Output goes to `outputs/reproduce_c1/from_predictions/` or `outputs/reproduce_c1/full/`. The script stops if the directory already exists, so earlier results are never overwritten.
- Both options compare their output with the saved C1 row by row. Option 1 reproduces the original submission byte for byte (OOF AUC 0.949300); option 2 reports its OOF AUC and the largest difference.

The full pipeline:

1. Read the fixed folds from `folds.csv`.
2. Train LightGBM on the 24 raw features plus 27 digit-based target encodings (computed with an inner 5-fold split inside each outer training part), once for each of five seeds (42, 7, 123, 2024, 31415), and average the results.
3. Train CatBoost on the raw features plus the decimal parts of `hours_since_last_txn` and `amount_usd` as categorical features, with seed 42.
4. Blend 80% LightGBM and 20% CatBoost (nested weight selection chose 0.8 on all five folds).
5. Apply the zero-fraud zones: rows in a zone are ranked below all other rows, keeping their order within each group.
6. Write `submission.csv` in the ID order of the official template.

### Credits

- Zero-fraud zone rule: Weni Mohamed, "39,149 Zero-Fraud Rows (Z1-Z4)" notebook
- Public single-model OOF results on the same folds, which showed where my gap was: Weni Mohamed's Diverse OOF Pack, and the member list compiled in goodpjw2008's board-model notebook
- Post-competition comparison: write-ups by Altan Sener (2nd), Xin Feng (7th) and Oppenheimer (10th)

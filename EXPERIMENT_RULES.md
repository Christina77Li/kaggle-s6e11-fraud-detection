# 实验规则：Kaggle Playground S6E11 欺诈预测

本文件是每轮实验都必须遵守的固定规则。每轮 prompt 只写背景、目标和实验内容；与本文件冲突时，先停下来问我，不要自行取舍。

---

## 1. 项目基本信息

- 项目目录：`.`
- Python 环境：`.\.venv\Scripts\python.exe`
- 数据：`train.csv`（699,960 行）、`test.csv`（299,984 行）、`sample_submission.csv`
- 目标列：`is_fraud`；行标识：`id`
- 评价指标：ROC AUC（只看排序，不看概率校准）
- 原始特征：24 个（排除 `id` 和 `is_fraud`）
  - 类别特征（6 个）：`day_of_week`、`merchant_category`、`card_type`、`auth_method`、`channel`、`device_type`
  - 数值与布尔特征（18 个）：其余字段，布尔转 0/1

---

## 2. 冠军记录

### 已提交冠军

只在用户确认提交并给出 Public LB 后更新。

| 项目 | 内容 |
|---|---|
| 版本 | C1_zone |
| OOF AUC | 0.949300 |
| Public LB | 0.94951 |
| 提交文件 | `outputs/s6e11_round12/C1_zone/submission.csv` |

### 本地冠军

由 agent 按第 5 节更新，作为下一轮的比较基准。

| 项目 | 内容 |
|---|---|
| 版本 | C1_zone |
| OOF AUC | 0.949300 |
| 提交文件 | `outputs/s6e11_round12/C1_zone/submission.csv` |

历史提交（多个文件同名 `submission.csv`，一律以完整路径区分）：

| 日期 | 版本 | OOF AUC | Public LB | 提交文件 |
|---|---|---:|---:|---|
| 2026-11-26 | LightGBM 基线 + CatBoost（700 轮）50/50 概率融合 | 0.946391 | 0.94681 | `outputs/rank_blend_diagnostics/probability_blend_submission.csv` |
| 2026-11-30 | 调参 LightGBM + 补训 CatBoost（4,000 轮上限）50/50 概率融合 | 0.947037 | 0.94740 | `outputs/s6e11_followup/tuned_blend/submission.csv` |
| 2026-11-30 | 调参 LightGBM + 补训 CatBoost 嵌套加权融合 | 0.947214 | 0.94744 | `outputs/s6e11_round4/nested_weighted_blend/submission.csv` |
| 日期未提供 | B3_new_cat_zone · 五种子 F1 LightGBM 与新 CatBoost 嵌套融合 + zone | 0.948439 | 0.94888 | `outputs/s6e11_round11/B3_new_cat_zone/submission.csv` |
| 2026-11-30 | nested_weighted_blend_zone | 0.947303 | 0.94752 | `outputs/s6e11_round8/nested_weighted_blend_zone/submission.csv` |
| 2026-11-30 | C1_zone | 0.949300 | 0.94951 | `outputs/s6e11_round12/C1_zone/submission.csv` |

### 最终提交候选

- `C1_zone`（已在 Kaggle 勾选）。
- `nested_weighted_blend_zone`（已在 Kaggle 勾选）。

最终在 Kaggle 勾选哪些提交由用户决定。除非用户在 prompt 中明确要求，agent 不得修改本小节。

---

## 3. 禁止事项

- 不上传 Kaggle。提交由我本人操作。
- 不删除、不覆盖任何已有的 `outputs/` 子目录和文件。每轮实验写入新目录。
- 不修改 `train.csv`、`test.csv`、`sample_submission.csv`。
- 不修改分折文件 `outputs/lightgbm_baseline/folds.csv`。
- 不在 prompt 没有要求时自行调参、加特征或换模型。
- 不报告没有实际运行或没有核对过的数字，不推测结果。
- 新建的目录和文件必须继承上级目录的权限，不要设置独立的访问控制。权限检查适用于所有新建的目录和文件，包括 `outputs/`、`release/` 等目录及其中的文件，也包括被 `.gitignore` 排除、未纳入 Git 的目录和文件。每轮结束前，对本轮新建的目录执行 `icacls <目录> /reset /T`，并确认结果中包含 Authenticated Users。

---

## 4. 验证协议

- 所有实验必须复用 `outputs/lightgbm_baseline/folds.csv`，按 `id` 关联折号。
- 每个模型都要保存：
  - OOF 预测 `oof.csv`：每条训练记录恰好一条，列为 `id, fold, is_fraud, prediction`。这里的 `is_fraud` 是训练标签。
  - 测试预测 `test_pred.csv`：五折模型预测的算术平均，列为 `id, prediction`。
  - 不要把测试预测命名为 `test.csv`，避免和原始数据 `test.csv` 混淆。
- 列名含义统一如下：
  - `prediction`：模型输出的概率或分数
  - `is_fraud`：在 `oof.csv` 中是训练标签；只有在上传用的 `submission.csv` 中才表示预测概率（这是 Kaggle 要求的格式）
- 早停只能使用该折的验证集。
- 一切预处理（编码、标准化、频率统计、目标编码等）只在该折训练部分上拟合。
  - 例外：不使用标签的统计量（如取值频率）可以用训练集 + 测试集合并计算，但必须在报告中写明。
- 目标编码类特征必须在训练部分内部再做折内编码，防止泄漏。

### 调参

- 默认在第 1–3 折上搜参数，第 4–5 折不参与选参。
- 报告调参效果时，必须分别给出第 1–3 折和第 4–5 折上相对未调参版本的提升，用第 4–5 折判断真实增益。
- 保存最优参数、搜索记录（每次 trial 的参数和分数）和随机种子。

### 融合

- 融合权重不能直接在全部 OOF 上选。必须用嵌套方式：用 4 折的 OOF 选权重，在剩下 1 折上评估，轮流 5 次。
- 报告每折选中的权重、每折 AUC 和拼接后的整体 OOF AUC。
- 测试集预测使用 5 次所选权重的平均值。
- 等权融合不需要选权重，可以直接在全部 OOF 上评估。

### 随机种子

- round6 测得调参 LightGBM 五个种子之间的 OOF AUC 最大差为 0.000220，原种子 42 是其中最高的一个。配对 bootstrap 只衡量评估样本的不确定性，不包含这部分训练波动。
- 今后比较 LightGBM 候选时，双方都使用同一组 5 个种子（42、7、123、2024、31415）平均后的模型。
- 如果本地冠军含单种子 LightGBM，以本地冠军为正式基准，同时附上同五种子对照。两项配对 bootstrap 的 CI 下限均大于零才可更换冠军；结论不一致时保留冠军并由用户决定。本地冠军的 LightGBM 已为五种子平均时，此过渡条款自动不再适用。
- CatBoost 等训练成本高的模型可以只用单种子，但必须在报告中注明。

---

## 5. 判断规则（对所有候选统一适用）

每个候选（单模型、融合、加特征版本都算）都与**本地冠军**比较，不与同类实验比较。

1. **配对 bootstrap**：对 OOF 行做分层有放回抽样（正负例分别抽，保持正例数不变），1000 次，`random_state=42`。每次在同一批抽样行上计算候选和冠军的 AUC 差值。
2. 报告差值的均值、95% 置信区间，以及逐折 AUC 差值和提升的折数。
3. **达标**：95% 置信区间下限 > 0。
4. 多个候选达标时，在达标候选之间两两做配对 bootstrap（同样的抽样设置）：
   - 某个候选显著优于其他所有达标候选（差值 CI 下限 > 0），选它。
   - 否则视为没有显著差异，按以下顺序选：
     (1) 相对本地冠军的 CI 下限更高；
     (2) 提升折数更多；
     (3) 更简单（单模型优于融合、特征更少）。
   - 在报告中写明选择依据。
5. 单轮候选超过 5 个时，在报告中提醒多重比较风险；
   CI 下限 < 0.00002 的达标候选，标注为“边缘达标”。
6. 没有候选达标时，不生成提交文件，在报告里写明“本轮无新冠军”。
7. 达标但只有 ≤ 2/5 折提升的，需要在风险里特别指出。
8. 候选相对本地冠军的 OOF 提升小于 0.000220 时，即使达标，也在报告中标注“低于种子波动”。不涉及模型训练的确定性后处理不适用此标注。

---

## 6. 输出规范

- 每轮新建目录：`outputs/s6e11_round<N>/`，N 为轮次编号，依次递增。
- 每个实验一个子目录，至少包含：
  - `oof.csv`、`test_pred.csv`（格式见第 4 节）
  - `params.json`：全部参数和随机种子
  - `metrics.json`：整体 OOF AUC、逐折 AUC、逐折最佳迭代、逐折训练耗时
- 本轮汇总放在本轮目录根部：`summary.csv`，以及每个判断用的 `bootstrap.csv`。
- 实验记录只追加到 `outputs/experiments_v2.csv`，这是唯一的实验总表。
  - `outputs/s6e11_followup/experiments.csv` 是旧表，已冻结，不再写入。
  - `outputs/index.csv` 只用于查找文件位置，不作为提交状态的依据。
- `experiments_v2.csv` 的列为：
  `round, experiment, description, oof_auc, fold1_auc, fold2_auc, fold3_auc, fold4_auc, fold5_auc, delta_vs_champion, ci_low, ci_high, folds_improved, passed, submission_path, submitted, public_lb, output_dir`
  - `submission_path` 写提交文件相对仓库根目录的完整路径，没有生成提交文件就留空。
  - `submitted` 和 `public_lb`：agent 不得自行推断。我在 prompt 中明确给出时照填，否则留空。
- 提交文件统一命名为 `submission.csv`，放在对应实验子目录里；查找和引用时一律使用完整路径。

### 历史结果

- round3 之前的原始产物保留在原位置，不移动、不改名：
  - round1：`outputs/lightgbm_baseline/`、`outputs/catboost_blend/`、`outputs/rank_blend_diagnostics/`
  - round2：`outputs/s6e11_followup/`、`outputs/catboost_4000/`、`outputs/catboost_4000_risk_count/`
- 规范化副本放在 `outputs/s6e11_round1/`（4 个实验）、`outputs/s6e11_round2/`（10 个实验），以 `outputs/index.csv` 为准查找。
- `rank_blend_700` 没有保存测试预测，不能用于生成提交文件。
- 读取历史结果时优先使用规范化副本。
- 分折文件仍然使用原路径 `outputs/lightgbm_baseline/folds.csv`。

### 提交文件校验（生成后必须重新读取文件核对）

- 列名为 `id,is_fraud`
- 行数 299,984，ID 唯一、无遗漏
- ID 与 `sample_submission.csv` 逐行一致
- 预测值均为 `[0,1]` 内的有限数值
- 测试预测与 OOF 使用同一个融合公式和权重

- 每轮结束、汇报之前执行 git commit，message 格式为 `round<N>: <一句话结论>`。不要 push，不要修改 .gitignore。

---

## 7. 汇报格式

1. **一句话结论**：本轮是否产生新冠军，是哪个版本，OOF AUC 和相对冠军的差值。
2. **结果表**：每个实验一行，列出整体 OOF AUC、相对冠军差值、95% 置信区间、提升折数、是否达标。
3. **逐折明细**：每个实验的逐折 AUC 和相对冠军的逐折差值。
4. **耗时**：每个模型的逐折训练耗时和合计耗时。
5. **风险与异常**：可能的偏差、撞到迭代上限、异常折、校验中发现的问题等。
6. **文件路径**：本轮新产物的位置。

数字保留 6 位小数；差值用未舍入的分数计算。

---

## 8. 什么时候停下来问我

- 需要的文件缺失或格式与预期不符。
- prompt 与本文件规则冲突，或规则有歧义。
- 单次实验预计耗时超过 2 小时。
- 发现疑似数据泄漏、OOF 与已保存结果无法复现等异常。
- 需要删除、覆盖文件或修改分折。

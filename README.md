# Telco Customer Churn — Leakage-Safe Prediction & Retention Decisions

Predicts which telecom customers are likely to cancel, explains why, and
recommends an action based on **estimated business cost, not accuracy**.

**[Open the live dashboard](https://aradrp.github.io/Customer_Churn_Prediction/)** (in Persian, nothing to install;
the first visit takes a minute or two because Python itself runs in your browser).

Trained and evaluated on the public
[Kaggle Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn):
**7,043 customers, 21 columns, 26.5% churn rate.** It is IBM sample data about a fictional
telecom company. Every number below is
read from the files in `reports/`, produced by `python -m src.train` on that data.

---

## 1. What this project does

1. **Audits and cleans** the raw data (schema check, `TotalCharges` coercion,
   duplicate / missing-value checks, `customerID` kept out of the features).
2. **Compares five models** (Dummy, Logistic Regression, Decision Tree, Random
   Forest, Gradient Boosting) on a held-out validation set, tunes the two best
   with `RandomizedSearchCV` over a 5-fold `StratifiedKFold`, and compares four
   imbalance strategies (none, `class_weight`, SMOTE, random oversampling).
3. **Chooses the decision threshold by business cost**
   (`false negative = $500`, `false positive = $30`) on the validation set, then
   evaluates on the test set, and compares the model with contacting nobody or
   everybody.
4. **Adds deep learning**: five small PyTorch networks (MLP, Wide & Deep,
   ResNet, 1D-CNN, autoencoder) and a soft-voting ensemble, trained and compared
   with the classical models under the same protocol.
5. **Explains the model** with logistic-regression coefficients, permutation
   importance and SHAP, plus a look at true-positive / false-positive /
   false-negative examples.
6. **Estimates when customers leave** with survival analysis (Kaplan-Meier, Cox).
7. **Audits fairness** by gender and age group.
8. **Groups customers** with K-Means and suggests an offer for each group.
9. **Answers "what if ...?"**: how the predicted risk changes with another contract,
   an extra service or automatic payment.
10. **Shows it in a Persian dashboard** (Streamlit), locally or [online](https://aradrp.github.io/Customer_Churn_Prediction/):
    score one customer and see why, try what-if scenarios, build a call list, compare
    customer groups, and try different campaign costs.
11. **Serves predictions** through a FastAPI app and writes `predictions.csv`
    with probability, risk group and a recommended action per customer.

---

## 2. Results

### Model comparison — validation set, threshold 0.5

| Model | ROC-AUC | PR-AUC | Precision | Recall |
|---|---|---|---|---|
| Gradient Boosting | 0.8369 | 0.6434 | 0.6827 | 0.5053 |
| Logistic Regression | 0.8360 | 0.6409 | 0.6698 | 0.5125 |
| Random Forest | 0.8310 | 0.6354 | 0.6602 | 0.4840 |
| Decision Tree | 0.8136 | 0.5774 | 0.5913 | 0.4377 |
| Dummy | 0.5020 | 0.2666 | 0.2688 | 0.2669 |

Gradient Boosting and Logistic Regression are effectively tied
(0.8369 vs 0.8360). After tuning, 5-fold CV ROC-AUC was
0.8477 ± 0.0037 for Gradient Boosting and 0.8489 ± 0.0050 for Logistic
Regression (`C=0.1`) — again within noise. **Logistic Regression was selected**
because it scored marginally higher in CV and is simpler and directly
interpretable.

### Final model on the held-out test set (threshold = 0.04)

| Metric | Value |
|---|---|
| ROC-AUC | 0.8544 |
| PR-AUC | 0.6689 |
| Recall | 0.9964 |
| Precision | 0.3436 |
| F1 | 0.5110 |
| Accuracy | 0.4948 |
| Confusion matrix (TN / FP / FN / TP) | 244 / 533 / 1 / 279 |
| Expected cost on test (1×$500 + 533×$30) | $16,490 |

**How to read this.** ROC-AUC (~0.85) is the honest measure of how well the
model ranks customers. Accuracy is low and recall is very high *by design*: with
a missed churner assumed to cost about 16.7× an unnecessary contact, the
cost-optimal policy flags 77% of customers and accepts many false alarms.

### Threshold selection

Thresholds from 0.01 to 0.95 (step 0.01) were scored on the **validation**
set with `cost = FN × $500 + FP × $30`; the minimum
($18,850 on validation) is at **0.04**, then frozen before scoring the test set.
For perfectly calibrated probabilities theory gives 30 / (30 + 500) ≈ 0.057, so
a value this low is expected.

Sensitivity to the cost assumption (validation set):

| Assumed FN cost | Optimal threshold | Expected cost | Precision | Recall |
|---|---|---|---|---|
| $200 | 0.11 | 15,870 | 0.411 | 0.915 |
| $500 | 0.04 | 18,850 | 0.336 | 0.982 |
| $1000 | 0.03 | 20,760 | 0.320 | 0.989 |
| $2000 | 0.03 | 23,760 | 0.320 | 0.989 |

*Earlier versions searched from 0.05, and the optimum sat on that edge. The wider
grid removes the problem. On the test set the old threshold 0.05 would have cost
$15,880, slightly less than 0.04. The threshold was not changed back, because
choosing it from test results would make the test set useless. The difference
comes from a few customers. The $500 / $30 figures are illustrative assumptions,
not this business's real costs.*

### What is the model worth? (`src/business.py`, test set)

| Policy | Customers contacted | Churners missed | Cost | Model saves (95% bootstrap interval) |
|---|---|---|---|---|
| Contact nobody | 0 | 280 | $140,000 | $123,510 [109,046, 138,510] |
| Contact everyone | 1,057 | 0 | $23,310 | **$6,820 (29%)** [5,480, 7,901] |
| Use the model | 812 | 1 | $16,490 | – |

**If the offer does not always work.** The cost above assumes every contacted
churner stays. Here only a share of them does, and every contact costs $30.
Contacting pays off when `p × success rate × $500 > $30`, so a weaker offer needs a
higher threshold (chosen on validation, cost on test):

| Offer success | Threshold | Contacted | Model | Everyone | Nobody |
|---|---|---|---|---|---|
| 10% | 0.57 | 17% | $139,110 | $157,710 | $140,000 |
| 20% | 0.26 | 42% | $130,660 | $143,710 | $140,000 |
| 30% | 0.20 | 49% | $118,370 | $129,710 | $140,000 |
| 50% | 0.08 | 66% | $92,780 | $101,710 | $140,000 |
| 70% | 0.08 | 66% | $65,480 | $73,710 | $140,000 |
| 100% | 0.04 | 77% | $24,860 | $31,710 | $140,000 |

With a 10–20% success rate, contacting everyone is worse than doing nothing, and
only a targeted campaign pays off.

**If the team can only call some customers**, starting with the highest risk:

| Customers called | Churners reached | Precision | Compared with random calls |
|---|---|---|---|
| 10% | 28% | 0.736 | 2.8× |
| 20% | 51% | 0.682 | 2.6× |
| 30% | 67% | 0.590 | 2.2× |
| 50% | 89% | 0.472 | 1.8× |

### Imbalance strategies (run on Gradient Boosting, the pre-tuning leader; validation, threshold 0.5)

| Strategy | ROC-AUC | PR-AUC | Precision | Recall |
|---|---|---|---|---|
| none | 0.8369 | 0.6434 | 0.6827 | 0.5053 |
| class_weight_balanced | 0.8369 | 0.6434 | 0.6827 | 0.5053 |
| smote | 0.8361 | 0.6334 | 0.6087 | 0.6477 |
| random_oversample | 0.8374 | 0.6342 | 0.5303 | 0.7794 |

`class_weight_balanced` is identical to `none` because
`GradientBoostingClassifier` has no `class_weight` parameter — that row is
a no-op, not evidence that class weights don't help. SMOTE and random
oversampling raise recall at the cost of precision, as expected; neither
improves ROC-AUC meaningfully.

### What drives churn

Permutation importance (validation set, ROC-AUC drop, 10 repeats):

| Feature | Importance |
|---|---|
| tenure | 0.1755 ± 0.0111 |
| Contract | 0.0366 ± 0.0046 |
| TotalCharges | 0.0257 ± 0.0051 |
| InternetService | 0.0151 ± 0.0037 |
| PaymentMethod | 0.0046 ± 0.0015 |

Largest logistic-regression coefficients (standardized numeric features,
one-hot categoricals):

| Feature | Coefficient |
|---|---|
| Contract_Month-to-month | +0.729 |
| Contract_Two year | -0.694 |
| tenure | -0.487 |
| InternetService_Fiber optic | +0.387 |
| InternetService_DSL | -0.337 |
| is_new_customer | +0.269 |

Both views agree: short tenure and month-to-month contracts raise churn
risk; two-year contracts and longer tenure lower it; fiber-optic internet
and electronic-check payment (+0.25) raise it. These are **associations in
observational data, not proven causes.**

### Deep learning (`python -m src.train_deep`)

Five simple networks, each wrapped as a scikit-learn classifier so it runs
inside the same leakage-safe pipeline (54 input features after encoding):

| Network | Idea |
|---|---|
| `mlp` | Two hidden layers with batch normalisation and dropout |
| `wide_deep` | Logistic regression + MLP, outputs added together |
| `resnet` | Residual blocks: each block adds a small correction to its input |
| `cnn1d` | 1D convolutions sliding over the feature vector |
| `autoencoder` | Short code that must both rebuild the customer and predict churn |

Training uses Adam, mini-batches and early stopping. The rows for early stopping
are split off from the training rows, so validation and test stay untouched.

**5-fold CV ROC-AUC on the training set** (same folds for every model):

| Model | Untuned | Tuned |
|---|---|---|
| Ensemble (LR + GB + 1D-CNN, average probability) | – | **0.8502 ± 0.0050** |
| Logistic Regression | – | 0.8489 ± 0.0050 |
| 1D-CNN | 0.8479 ± 0.0057 | 0.8487 ± 0.0062 |
| Autoencoder | 0.8469 ± 0.0058 | 0.8479 ± 0.0050 |
| Gradient Boosting | – | 0.8477 ± 0.0037 |
| Wide & Deep | 0.8447 ± 0.0033 | – |
| MLP | 0.8440 ± 0.0056 | – |
| ResNet | 0.8407 ± 0.0024 | – |

![CV comparison](reports/figures/deep_vs_classical_cv.png)

**Test set**, each model at its own threshold frozen on validation. The last
column is the ROC-AUC difference to logistic regression with a 95% paired
bootstrap interval:

| Model | Threshold | ROC-AUC | PR-AUC | Recall | Precision | Cost | Δ ROC-AUC vs LR |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.04 | 0.8544 | 0.6689 | 0.9964 | 0.3436 | $16,490 | – |
| Gradient Boosting | 0.06 | 0.8540 | 0.6734 | 0.9893 | 0.3616 | $16,170 | -0.0003 [-0.0061, 0.0059] |
| 1D-CNN | 0.05 | 0.8560 | 0.6646 | 0.9964 | 0.3509 | $15,980 | +0.0016 [-0.0018, 0.0053] |
| Ensemble | 0.05 | 0.8561 | 0.6709 | 0.9964 | 0.3523 | $15,890 | +0.0018 [-0.0008, 0.0045] |

**Conclusion: the networks match the classical models but do not beat them.**
Every interval contains 0. With about 4,900 training rows and mostly linear
effects this is a common outcome on tabular data. Logistic regression therefore
**stays the production model**: equal quality, faster and easier to explain.

Further findings:

- **Loss functions** (1D-CNN, validation, threshold 0.5): weighted BCE raises
  recall from 0.626 to 0.815 but lowers precision from 0.624 to 0.499 and worsens
  the Brier score from 0.139 to 0.172. Focal loss does not help. ROC-AUC stays
  within 0.836–0.838 for all three.
- **Random seed** hardly matters: 0.8345 ± 0.0005 validation ROC-AUC over 5 seeds.
- **Same drivers**: the 1D-CNN also relies mostly on `tenure`, `TotalCharges` and
  `Contract` (`reports/figures/deep_permutation_importance.png`).

### When do customers leave? (`python -m src.survival`)

The classifier says *who* is likely to leave; survival analysis adds *when*.
`tenure` is the time observed, and customers who are still here count as "at least
this long". Fitted on the training set, checked on the test set.

![Survival curves](reports/figures/survival_curves.png)

| Contract | Still here after 12 months | 24 months | 48 months |
|---|---|---|---|
| Month-to-month | 70.0% | 57.5% | 39.1% |
| One year | 99.4% | 98.5% | 92.4% |
| Two year | 100% | 100% | 99.6% |

- **The first six months are the critical period.** Month-to-month customers leave at
  4.3% per month in months 1–6, and at 1.5–2.0% per month from month 7 to 48. One-year
  customers leave mostly late: 1.0% per month after month 48.
- **Cox model** (hazard ratio above 1 = leaves faster): mailed check 1.95 and electronic
  check 1.91 (against automatic payment), fiber optic 1.50 (against DSL), tech support
  0.67, online security 0.56. Gender and being a senior citizen show no clear effect once the
  other attributes are included.
- **Quality on the test set:** C-index 0.851 [0.833, 0.870]. Predicted and observed
  survival agree well in three of four risk groups. For the riskiest quarter the
  model is somewhat too pessimistic (24 months: 34% predicted, 40% observed).
- **Outlook:** a current month-to-month customer has on average a 25% chance of leaving within
  12 months, against 8% (one year) and 2% (two years).

The contract breaks the Cox assumption of a constant effect, so each contract type
gets its own baseline curve. Several other effects also change over time
(`assumption_p` in `reports/survival_hazard_ratios.csv`); their ratios are averages.

### Is the model fair? (`python -m src.fairness`)

The final model on the test set, by group (differences with 95% bootstrap intervals
are in `reports/fairness_differences.csv`):

| Group | Customers | Real churn | Contacted | Churners found | Contacted without need | ROC-AUC |
|---|---|---|---|---|---|---|
| Women | 529 | 27.0% | 77.9% | 99.3% | 69.9% | 0.853 |
| Men | 528 | 25.9% | 75.8% | 100% | 67.3% | 0.855 |
| Seniors | 169 | 44.4% | 94.7% | 100% | 90.4% | 0.779 |
| Non-seniors | 888 | 23.1% | 73.4% | 99.5% | 65.6% | 0.857 |

- **Women and men:** no clear difference in any metric.
- **Seniors:** contacted more often (+21 points [17, 26]), including loyal seniors
  (+25 points [17, 32]). They really do churn almost twice as often, and their
  probabilities are not clearly too high or too low. But the model ranks seniors
  less well (ROC-AUC −0.08 [−0.16, −0.01]).
- **Removing gender and age from the inputs barely helps:** the gap in unnecessary contacts
  only falls from 25 to 23 points, because contract, internet type and payment method carry
  the same information. ROC-AUC changes by −0.0014 [−0.0029, 0.0001].

Here a contact means a helpful offer, so contacting seniors more often is a small harm.
The same model must not be used to refuse a service or raise a price.

### What should we offer, and to whom? (`python -m src.segments`)

K-Means groups the training customers by `tenure` and `MonthlyCharges` only; `Churn` is not
used. Four groups separate best (silhouette 0.480, against 0.414–0.446 for 2, 3, 5, 6 or 7 groups) and are
found again on resampled customers (adjusted Rand index 0.985). On the test set:

![Customer segments](reports/figures/customer_segments.png)

| Group | Customers | Median tenure | Median bill | Churn | Share of churners | Share of lost revenue | Suggested offer |
|---|---|---|---|---|---|---|---|
| New, high bill | 357 | 13 months | $80 | 49.9% | 64% | 70% | One-year contract with a discount, free tech support at the start |
| New, low bill | 236 | 8 months | $25 | 24.2% | 20% | 10% | Welcome message, help with automatic payment |
| Long-standing, high bill | 291 | 61 months | $94 | 12.7% | 13% | 18% | Loyalty reward, bill review |
| Long-standing, low bill | 173 | 51 months | $25 | 4.6% | 3% | 2% | None needed |

The model says *who* to contact, the group says *what* to offer. The groups are practical
slices rather than natural clusters, and the offers have not been tested on real customers.

### What if ...? (`python -m src.whatif`)

Each scenario changes one attribute and scores the customer again. Added services also raise
the bill by their usual price (about $5 a month, learned from the training set). Average over the test
customers who could get the offer:

| Change | Eligible customers | Risk before | Risk after | Change (points) |
|---|---|---|---|---|
| Two-year contract | 807 | 34.3% | 15.6% | −18.7 |
| One-year contract | 583 | 43.2% | 29.1% | −14.1 |
| Tech support | 542 | 41.8% | 35.4% | −6.5 |
| Online security | 528 | 42.3% | 36.6% | −5.7 |
| Automatic payment | 598 | 34.7% | 30.7% | −3.9 |
| Online backup | 483 | 40.2% | 37.7% | −2.5 |

This is what the *model* expects, not proof of cause and effect: customers who chose a long
contract were probably more loyal to begin with. Only an experiment can show the real effect.

### Data quality

11 customers have a blank `TotalCharges`; all of them have `tenure = 0`
(new accounts that have not been billed yet). They are imputed inside the
pipeline, not dropped. No duplicate rows or duplicate `customerID` values.

---

## 3. How leakage is prevented

- **Split first.** A stratified 70 / 15 / 15 train / validation / test split
  (seed 42) happens before anything is learned from the data. The only
  steps before the split are stateless (type coercion, duplicate removal).
- **Everything that learns lives in the pipeline.** Imputation medians,
  scaler mean/std and one-hot vocabularies are `Pipeline` /
  `ColumnTransformer` steps; SMOTE and random oversampling sit inside an
  `imblearn` pipeline, so they only ever touch the rows that pipeline is
  being fit on.
- **Three data roles.** Hyperparameters are tuned with CV on the training
  set only. The validation set ranks models and picks the threshold. The
  test set is scored only after thresholds are frozen. It has been scored for the
  final classical model and for the deep-learning comparison, and it was not used
  to choose a model, a setting or a threshold.
- **`customerID` is excluded** from the features.

### Tests (`tests/test_leakage.py`)

The leakage tests are designed so that they can fail:

- The validation split is deliberately made very different from training
  (shifted `TotalCharges` and `tenure`, missing values, a payment method that
  exists only in validation). Fitted medians, means and category lists must
  equal statistics computed independently with pandas on the **training rows
  only**.
- A **negative control** fits on train + validation pooled and asserts the
  same check flags it.
- The real code paths `compare_models` and `tune_finalist` from `src/train.py`
  are tested, not just hand-built pipelines.
- A spy step inside cross-validation records which rows each fold's
  preprocessing was fit on: always exactly the fold's training rows, never the
  held-out ones.
- Predictions for a row must be identical alone or inside a batch (catches
  statistics learned at transform time).
- Resampling is applied only to the training rows the pipeline is fit on, and
  not at inference.

`tests/test_deep_models.py` applies the same checks to the networks: preprocessing
learned from training rows only, and predictions that do not depend on the other
rows in the batch (which would expose batch normalisation left in training mode).
It also tests reproducibility, early stopping, the loss functions, and that every
architecture can learn a non-linear pattern.

As a check on the leakage tests themselves, deliberately injecting leaks (fitting on
train + validation inside `compare_models`; an imputer or scaler that learns
from the batch being scored) made them fail.

---

## 4. Evaluation protocol — and what it is *not*

Model selection uses `RandomizedSearchCV` with `StratifiedKFold` (5 folds) on
the training set. **This is not nested cross-validation**: the CV score used to
pick the final model comes from the same folds that tuned its
hyperparameters, so it is slightly optimistic. The honest estimate is the
test-set evaluation above. Test-set size is 1,057
customers, so metrics carry sampling noise (see the bootstrap CI in notebook 04).

---

## 5. Repository structure

```
telco-churn-project/
├── data/raw/                 # put telco_churn.csv here
├── data/processed/           # frozen train / val / test splits
├── notebooks/                # 01 audit · 02 EDA · 03 modeling · 04 decision analysis · 05 deep learning
│                             # 06 survival and fairness · 07 segments and what-if
├── src/                      # data.py · features.py · evaluate.py · predict.py · train.py
│                             # deep_models.py (networks) · train_deep.py (experiments)
│                             # business.py (campaign cost) · explain.py (per-customer reasons)
│                             # survival.py (when customers leave) · fairness.py (audit by group)
│                             # segments.py (K-Means groups) · whatif.py (scenarios)
├── tests/                    # data · pipeline · leakage · deep models · business · explain · dashboard
│                             # survival · fairness · segments · what-if · web
├── web/                      # builds the online dashboard (GitHub Pages)
├── models/                   # fitted pipeline + metadata (joblib)
├── reports/                  # metrics tables and figures
├── dashboard.py              # Streamlit dashboard (Persian)
├── api.py                    # FastAPI: /health, /predict, /predict/batch
├── predictions.csv           # per-customer risk report for the test set
├── requirements.txt
└── README.md
```

Notebook 04 loads the model saved by `src.train` rather than refitting its
own, so its numbers match `models/model_metadata.json`.

---

## 6. Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle and save it as
`data/raw/telco_churn.csv`.

```bash
python -m src.train --data data/raw/telco_churn.csv   # train, tune, pick threshold, write reports
python -m src.train_deep                              # train and compare the neural networks (2-3 min, CPU only)
python -m src.survival                                # when do customers leave?
python -m src.fairness                                # audit by gender and age group
python -m src.segments                                # customer groups
python -m src.whatif                                  # average effect of each what-if scenario
pytest tests/ -v                                      # run the tests
streamlit run dashboard.py                            # open the Persian dashboard
uvicorn api:app --reload --port 8000                  # serve predictions
jupyter notebook notebooks/01_data_audit.ipynb        # run notebooks 01 → 07 in order
```

(`python -m src.train --synthetic` generates a schema-compatible fake dataset,
only for smoke-testing without the Kaggle file; it is not used for any result here.)

![Dashboard](reports/figures/dashboard.jpg)

### The online dashboard

The [online version](https://aradrp.github.io/Customer_Churn_Prediction/) is the same `dashboard.py`. It runs with
[stlite](https://github.com/whitphx/stlite) (Streamlit in the browser), so there is no server, and a CSV
file that a visitor uploads never leaves their computer. The browser has another
scikit-learn version, so `web/start.py` fits the final model again on the same training data and stops
if any test probability differs from the saved model by more than 0.001. After every push to `main`,
GitHub Actions runs the tests and then publishes the site. To build it locally:

```bash
python web/build.py
python -m http.server -d site 8600        # open http://localhost:8600
```

The best network is saved in the same format as the main model, so it can score
customers from a JSON file (a list of records like the one below):

```bash
python -m src.predict --input customers.json --model models/deep_churn_pipeline.joblib --metadata models/deep_model_metadata.joblib
```

Example API request:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
  "tenure": 5, "PhoneService": "Yes", "MultipleLines": "No",
  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
  "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 85.5, "TotalCharges": 427.5
}'
```

**Reproducibility.** Seed 42 is used for the split, models, CV and sampling.
`requirements.txt` gives version ranges, not exact pins. The reports in this
repo were produced with Python 3.12, pandas 2.3.3, scikit-learn 1.9.0,
numpy 2.4.4, imbalanced-learn 0.14.2 and shap 0.54.1; the
final model was later retrained with scikit-learn 1.9.1 and numpy 2.5.4 and gave the
same ROC-AUC. The deep-learning reports were
produced with PyTorch 2.16.0 on CPU, scikit-learn 1.9.1 and numpy 2.5.4; two full
runs gave the same scores, but other versions or hardware can change the last digits. A model pickled with one
scikit-learn version may not load cleanly under another, so retrain rather
than copying `models/*.joblib` across environments.

---

## 7. Limitations

- **The data describes a fictional company** (IBM sample data). The method carries over to a
  real operator; the numbers do not, so the model has to be retrained on that operator's data.
- **Cost assumptions are illustrative** ($500 / $30); replace
  `DEFAULT_FN_COST` / `DEFAULT_FP_COST` in `src/evaluate.py` with real figures.
- **The cost-optimal threshold is aggressive** (recall 0.996, precision
  0.34): most contacts go to customers who would have stayed. With a realistic
  offer success rate or limited capacity the campaign is much smaller, see
  "What is the model worth?".
- **Risk group and decision are separate.** `risk_group` uses fixed limits (0.4 and
  0.7) while `prediction` uses the cost threshold, so a "Low" risk customer in
  `predictions.csv` can still have `prediction = 1`.
- **Associations are not causal.** Acting on "month-to-month churns more"
  would need a controlled experiment.
- **Random split, not time-based.** Stability under changing offers or
  customer behaviour is untested; a deployment needs monitoring and retraining.
- **Small data for deep learning.** The networks might profit from more customers
  or from monthly usage histories, which this dataset does not contain. The
  1D-CNN also depends on the column order, which has no meaning here.
- **CV scores are slightly optimistic** (no nested CV); the test set is the
  reference.
- **Survival curves depend on how the data was collected.** The dataset is one snapshot, and
  its description says churners left "within the last month". If customers who left earlier
  are missing, real survival is lower than shown. Comparisons between groups are
  safer than the absolute percentages.
- **Attributes are known only at the end.** Long-standing customers had more time to add
  services or sign a longer contract, so part of the "protective" effect of services and contracts
  comes from staying long, not the other way round.
- **Offers and what-if effects are untested.** They follow from the model and the group profiles;
  a randomised experiment is needed before spending a real budget on them.
- **The fairness audit covers gender and age group only**, with 169 seniors in the test set, so
  smaller differences could stay unnoticed.

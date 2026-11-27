# FraudLens: Technical Guide

How FraudLens works, why each decision was made, and how to reproduce every number.
For a short overview, see the [README](README.md).

1. [Architecture](#1-architecture)
2. [The data](#2-the-data)
3. [Training pipeline](#3-training-pipeline)
4. [Design decisions](#4-design-decisions)
5. [Results](#5-results)
6. [Stricter evaluation](#6-stricter-evaluation)
7. [Scoring module, API and dashboard](#7-scoring-module-api-and-dashboard)
8. [Tests and CI](#8-tests-and-ci)
9. [Deployment](#9-deployment)
10. [Limitations and next steps](#10-limitations-and-next-steps)
11. [Project history](#11-project-history)

---

## 1. Architecture

```
TRAINING (offline, iteration_2_ulb/notebooks/)

  data/raw/creditcard.csv
          │
  02_preprocess.py ────▶ data/processed/train.csv, test.csv  +  models/scaler.pkl
          │
  03_train_models.py ──▶ models/rf_model.pkl, gb_model.pkl, ada_model.pkl
          │
  05_evaluate.py ──────▶ reports/metrics.json

SERVING (online)

  Streamlit dashboard ──┐
                        ├──▶ backend/scoring.py ──▶ scaler.pkl + the three model files
  FastAPI service ──────┘
```

Each training script does one job and saves its output for the next one, so a step can be
re-run on its own and no model is trained twice. At serving time the API and the dashboard
share one module, `backend/scoring.py`, so they prepare and score a transaction in exactly
the same way. The dashboard also reads `reports/metrics.json` for its official results table.

---

## 2. The data

The [ULB credit-card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):
two days of European card payments from September 2013.

| | |
|---|---|
| Transactions | 284,807 |
| Frauds | 492 (0.17%) |
| Columns | `Time`, `V1`–`V28`, `Amount`, `Class` (1 = fraud) |
| Missing values | None |

- `V1`–`V28` are the output of PCA. The bank transformed the original details this way for
  privacy, so the individual columns have no human meaning.
- `Time` is seconds since the first transaction in the dataset (not the time of day).
- `Amount` is the transaction value.

The 150 MB file is too big for GitHub. Download it from Kaggle into `iteration_2_ulb/data/raw/`.

---

## 3. Training pipeline

All scripts live in `iteration_2_ulb/notebooks/` and can be run from any folder.
Shared paths, the random seed (42) and the split size (20%) are in `common.py`.

| Script | Reads | Writes | What it does |
|---|---|---|---|
| `01_explore.py` | raw data | — | Shape, class balance, missing values. |
| `02_preprocess.py` | raw data | `train.csv`, `test.csv`, `scaler.pkl` | Splits 80/20 (stratified), **then** fits the scaler on the training rows only and scales `Amount` and `Time`. |
| `03_train_models.py` | `train.csv` | three model files | Balances the training data with SMOTE, trains Random Forest, Gradient Boosting and AdaBoost (100 estimators each). |
| `04_ensemble.py` | models, `test.csv` | — | Compares hard and soft voting with Random Forest alone. |
| `05_evaluate.py` | models, `test.csv` | `reports/metrics.json` | Final scores of all five detectors on the test set. |
| `06_improved_evaluation.py` | raw data | `reports/06_improved_evaluation.json` | Cross-validation, threshold tuning and calibration (section 6). Never changes `models/`. |
| `07_make_demo_sample.py` | raw data | `data/demo/test_sample.csv` | The 500 test-set transactions the dashboard shows. |

```bash
pip install -r iteration_2_ulb/notebooks/requirements.txt
python iteration_2_ulb/notebooks/02_preprocess.py
python iteration_2_ulb/notebooks/03_train_models.py   # the slow step: 10-20 minutes
python iteration_2_ulb/notebooks/04_ensemble.py
python iteration_2_ulb/notebooks/05_evaluate.py
```

Train: 227,845 rows (394 frauds). Test: 56,962 rows (98 frauds). After SMOTE the training
set has 227,451 frauds and 227,451 legitimate transactions.

---

## 4. Design decisions

**Precision, recall and F1 instead of accuracy.** A "model" that always answers
"legitimate" is 99.83% accurate and catches no fraud. Recall asks how much fraud was caught;
precision asks how many of the flagged transactions really were fraud.

**Split before anything learns from the data.** The scaler and SMOTE both learn from the
data they see, so they are fitted on the training part only. The test set must stay unseen in
every way. An earlier version fitted the scaler on all rows before splitting (mild data
leakage). Fixing it changed nothing measurable: the retrained Random Forest gives exactly the
same score to all 56,962 test transactions, and every detector has the same counts as before.
There are two reasons:

- The scaler's statistics barely moved: the mean and spread of `Amount` and `Time` changed by
  less than 0.25%, because 80% of the rows is almost the whole dataset.
- Tree models only compare values within one column ("is `V14` below −2.3?"), so they give
  the same answers whatever the scale. Only SMOTE, which measures distances between
  transactions, sees the scaling at all, and it created the same synthetic frauds with both
  scalers.

The split-first order is still the correct one: with a smaller dataset or a distance-based
model (k-nearest neighbours, SVM), the same leak would change the results.

**SMOTE on the training data only.** The test set must keep the real 0.17% fraud rate,
otherwise synthetic frauds would inflate the scores. SMOTE is better than copying the 394
frauds: copies add no new information, while SMOTE creates new points between real frauds.

**Random Forest as the final model.** All three models saw the same SMOTE data.
Random Forest builds 100 independent trees and averages their votes, so an over-eager tree
gets outvoted. Gradient Boosting and AdaBoost build their trees one after another, each
correcting the last, which amplified the synthetic fraud patterns: very high recall, very
poor precision.

**Ensembles did not help.** Combining models helps when they make different mistakes.
Gradient Boosting and AdaBoost make the same one (too many false alarms), so hard voting
lets them outvote Random Forest. Soft voting does better because Random Forest's low scores
pull the average down, but it still does not beat Random Forest alone.

**Real transactions in the dashboard, not a form.** Nobody can type 28 PCA values, so the
dashboard runs the models on real test-set transactions whose answer is known.

---

## 5. Results

On the untouched test set (56,962 transactions, 98 frauds), threshold 0.5, from `reports/metrics.json`:

| Detector | Precision | Recall | F1 | Caught | Missed | False alarms | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.8247 | 0.8163 | 0.8205 | 80 | 18 | 17 | 0.9688 | 0.8678 |
| Gradient Boosting | 0.1055 | 0.8980 | 0.1888 | 88 | 10 | 746 | 0.9807 | 0.6885 |
| AdaBoost | 0.0528 | 0.9082 | 0.0997 | 89 | 9 | 1,598 | 0.9747 | 0.7864 |
| Hard voting (2 of 3 agree) | 0.1390 | 0.8980 | 0.2408 | 88 | 10 | 545 | – | – |
| Soft voting (average score) | 0.4388 | 0.8776 | 0.5850 | 86 | 12 | 110 | 0.9805 | 0.8620 |

Random Forest confusion matrix: 56,847 legitimate transactions cleared, 17 false alarms, 18 frauds missed, 80 frauds caught.

**ROC-AUC versus PR-AUC.** With 0.17% fraud, ROC-AUC looks excellent for almost any model:
every model here scores above 0.96, including those with very poor precision. ROC-AUC counts
false alarms as a share of all 56,864 legitimate transactions, so even hundreds of them look
small. PR-AUC (average precision) measures precision at every level of recall, so each false
alarm is weighed against the 98 real frauds. That is why Gradient Boosting has the best
ROC-AUC (0.98) but the worst PR-AUC (0.69).

---

## 6. Stricter evaluation

A single test split with 98 frauds is a thin basis: each missed fraud moves recall by about one
point. `06_improved_evaluation.py` checks the Random Forest more carefully. Results are in
`reports/06_improved_evaluation.json`.

**Baseline.** The main pipeline rebuilt inside the script gives the same result as
`reports/metrics.json`: precision 0.8247, recall 0.8163,
17 false alarms, PR-AUC 0.8678.

**5-fold cross-validation** on the training data. Scaling and SMOTE sit inside a pipeline,
so each fold fits them on its own training part only.

| Metric | Mean ± std |
|---|---|
| Precision | 0.8817 ± 0.0327 |
| Recall | 0.7969 ± 0.0583 |
| F1 | 0.8353 ± 0.0280 |
| ROC-AUC | 0.9708 ± 0.0176 |
| PR-AUC | 0.8402 ± 0.0209 |

The single test-set result sits inside these ranges, so it was not a lucky split.

**Threshold.** 20% of the training data is held back as a validation split. The forest is
trained on the rest, and the best F1 threshold among 0.05, 0.10, … 0.95 (the dashboard
slider's choices) is picked on the validation split: **0.55**. On the test set
that gives precision 0.8778, recall 0.8061 and
11 false alarms. At 0.5, the same forest has precision 0.8421, recall 0.8163 and 15 false alarms, so 0.55 trades 1 more missed fraud for 4 fewer false alarms. The gain is small for one split, so the deployed model keeps 0.5; switching to 0.55 is a possible next step. (This forest is trained on 80% of the training data, so its numbers differ slightly from the deployed model.) The sweep below uses the test set for illustration only, never to choose:

| Threshold | Precision | Recall | F1 | False alarms | Missed |
|---|---|---|---|---|---|
| 0.1 | 0.32 | 0.90 | 0.47 | 188 | 10 |
| 0.2 | 0.58 | 0.89 | 0.70 | 62 | 11 |
| 0.3 | 0.72 | 0.86 | 0.79 | 32 | 14 |
| 0.4 | 0.77 | 0.84 | 0.80 | 24 | 16 |
| 0.5 | 0.84 | 0.82 | 0.83 | 15 | 18 |
| 0.6 | 0.89 | 0.81 | 0.84 | 10 | 19 |
| 0.7 | 0.91 | 0.76 | 0.83 | 7 | 24 |
| 0.8 | 0.96 | 0.71 | 0.82 | 3 | 28 |
| 0.9 | 0.97 | 0.62 | 0.76 | 2 | 37 |

**Calibration.** SMOTE trains the model on 50% fraud, so its scores run high: the average
score is 0.00466 against a real fraud rate of 0.00172.
Isotonic calibration, fitted on the validation split, brings the average to
0.00187, and the Brier score (lower is better) improves from
0.000597 to 0.000443. Calibration does not change the order of
the scores, so it would matter when a bank needs real probabilities (for example to estimate
expected losses), not for the ranking. The deployed model keeps the raw scores.

---

## 7. Scoring module, API and dashboard

### `backend/scoring.py`

Loads the scaler and the three models once, then:

1. `prepare(transactions)` checks that all 30 input columns are present, scales `Amount` and
   `Time` with the saved scaler and puts the columns in the order the models were trained on.
   Because the columns are named, scikit-learn raises an error if one is ever missing or misnamed.
2. `fraud_scores(transactions)` returns each model's fraud probability plus the soft-voting
   average, for any number of rows.

### API (`backend/app.py`, FastAPI)

| Route | What it does |
|---|---|
| `GET /health` | Returns `{"status": "ok"}`, for uptime checks. |
| `POST /predict` | Scores one transaction with Random Forest. Returns `{"prediction": "fraud" or "legitimate", "confidence": 0.0–1.0}`, where `confidence` is the fraud probability. |
| `POST /compare` | Scores one transaction with all three models and both ensembles. |
| `GET /docs` | Interactive documentation generated by FastAPI. |

- **Validation.** The request body is a Pydantic model with 30 required numbers. Missing
  fields, text such as `"1.5"`, booleans, infinity and NaN are rejected with a `422` response
  that names the bad fields.
- **Configuration** comes from environment variables: `CORS_ORIGINS` (comma-separated list
  of allowed websites, default `*`) and `PORT` (used by `python app.py`).
- The route handlers are plain `def`, so FastAPI runs them in a worker thread and the blocking
  scikit-learn call does not freeze the server.

### Dashboard (`dashboard/streamlit_app.py`, Streamlit)

- **Transactions:** by default the 500-row test-set sample (all 98 test frauds plus 402 random
  legitimate ones), or any uploaded CSV with the `creditcard.csv` columns. If the CSV has a
  `Class` column, every answer is checked against it. The sample is about 20% fraud so there
  is something to look at, which makes precision on the sample look better than in reality.
  The full test-set results are shown next to it.
- **Sidebar:** the detector (any model or ensemble) and the fraud threshold.
- **Tabs:** a transaction monitor (counts, table, confusion matrix, CSV download), a view of
  one transaction with every model's score, a side-by-side model comparison that reacts to the
  threshold, and a plain-language explanation.
- **Decision rule:** a transaction is flagged when its score is above the threshold, which at
  0.5 is exactly what scikit-learn's `predict()` does. Hard voting flags it when at least
  2 of the 3 models do.

---

## 8. Tests and CI

```bash
cd iteration_2_ulb/backend && pip install -r requirements-dev.txt && pytest
cd iteration_2_ulb/dashboard && pip install -r requirements.txt pytest && pytest
```

- **API and scoring (20 tests):** health check, valid predictions, `422` for missing,
  non-numeric and non-JSON input, the ensemble rules of `/compare`, the five known demo
  verdicts, column order, batch scores matching the API, and that the saved scaler was fitted
  on the training rows only (a regression test for the leakage fix).
- **Dashboard (4 tests):** runs the app headlessly with Streamlit's `AppTest` and checks that
  every detector, threshold and filter renders, and that the official results table matches
  `reports/metrics.json`.
- **CI:** GitHub Actions runs both suites on every pull request and every push to `main`
  (`.github/workflows/ci.yml`).

All dependencies are pinned to exact versions. `scikit-learn` must stay at `1.9.0`, the
version the model files were saved with.

---

## 9. Deployment

- **Dashboard:** Streamlit Community Cloud, at <https://fraudlens-app.streamlit.app/>.
  The main file is `iteration_2_ulb/dashboard/streamlit_app.py`, and Streamlit installs
  `iteration_2_ulb/dashboard/requirements.txt`. It redeploys on every push to `main`.
- **API:** runs on any Python host. On Render, for example: root directory
  `iteration_2_ulb/backend`, build command `pip install -r requirements.txt`, start command
  `uvicorn app:app --host 0.0.0.0 --port $PORT`. On the free tier the first request after a
  quiet period can take about a minute while the server wakes up.
- **Codespaces:** `.devcontainer/` installs the dashboard requirements and starts the
  dashboard automatically.

---

## 10. Limitations and next steps

**Limitations**

- **Scores are not probabilities.** SMOTE trains the model on 50% fraud, so scores run higher
  than the real fraud rate (section 6). Treat them as a ranking.
- **Old, anonymous data.** Two days of 2013 transactions; fraud patterns change. Because of
  PCA the model cannot explain *why* a transaction looks suspicious.
- **The demo is a demo.** CORS is open by default and the API has no authentication.

**Next steps**

- Compare SMOTE with class weights and undersampling, and try XGBoost or LightGBM.
- Choose the threshold from the cost of a missed fraud against the cost of a false alarm.
- Save the scaler and model as one scikit-learn `Pipeline`, so they can never be mismatched.
- Add a batch endpoint, request logging and an API key.

---

## 11. Project history

| When | Stage | What happened |
|---|---|---|
| July 2026 | Iteration 1 | E-commerce dataset (`Fraud_Data.csv`, 9.4% fraud). Recall stuck at 0.53: one feature, `time_to_purchase`, carried most of the signal and nothing else added much. Documented as a dead end in `iteration_1_fraud_data/Notes.md`. |
| July 2026 | Iteration 2 | Switched to the ULB dataset. Random Forest reached recall 0.82. |
| July–Aug 2026 | Version 1 | Flask API on Render and a React frontend on Vercel (the frontend was built by a mentor). |
| Oct 2026 | Version 2 | Flask replaced by FastAPI with validation and tests; React replaced by the Streamlit dashboard; GitHub Actions CI. |
| Nov 2026 | Version 2.1 | Leakage fix and retraining, one-step-per-script pipeline, results of the stricter evaluation, pinned dependencies. |

Versions 2 and 2.1 were built with help from an AI coding assistant (Claude).
The reasoning behind each step is in `iteration_2_ulb/NOTES.md`.

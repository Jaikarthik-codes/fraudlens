# 🔍 FraudLens

[![CI](https://github.com/Jaikarthik-codes/fraudlens/actions/workflows/ci.yml/badge.svg)](https://github.com/Jaikarthik-codes/fraudlens/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![Live demo](https://img.shields.io/badge/live%20demo-Streamlit-FF4B4B)](https://fraudlens-app.streamlit.app/)

**A machine-learning system that spots fraudulent credit-card transactions,** served through a
FastAPI service and a Streamlit dashboard.

**▶ Try it: [fraudlens-app.streamlit.app](https://fraudlens-app.streamlit.app/)**

![The FraudLens dashboard checking 500 real test-set transactions](docs/images/dashboard.png)

Out of every 1,000 card payments, fewer than 2 are fraud. FraudLens learns what those
few look like from 284,807 real transactions, and flags new ones that look suspicious.

> **Result:** on 56,962 transactions it had never seen, the final model catches **82%** of fraud (80 of 98), and **82%** of what it flags really is fraud (80 of 97).
> 5-fold cross-validation gives F1 **0.84 ± 0.03**, so this is not a lucky split.

---

## Why this is hard

Fraud is extremely rare: only **0.17%** of transactions in the data are fraud.

That breaks the obvious way of judging a model. A "model" that simply says
*"everything is legitimate"* is **99.83% accurate**, and catches zero fraud. So instead of
accuracy, FraudLens is judged on two questions:

| Question | Name | FraudLens |
|---|---|---|
| Of all the real fraud, how much did we catch? | **Recall** | 0.82 (80 of 98) |
| Of everything we flagged, how much was really fraud? | **Precision** | 0.82 (80 of 97) |

---

## How it works

```
 284,807 real transactions
          │
          ▼
 1. Split         80% to learn from, 20% kept aside as an unseen test
          │
          ▼
 2. Scale         Put Amount and Time on a similar scale to the other inputs
                  (the scaler learns from the training part only)
          │
          ▼
 3. Balance       SMOTE creates synthetic fraud examples, so the model
                  sees enough fraud to learn from (training data only)
          │
          ▼
 4. Train         Random Forest, Gradient Boosting and AdaBoost
          │
          ▼
 5. Test          Check every model on the unseen 20%
          │
          ▼
 6. Use           Dashboard and API run the best model (Random Forest)
```

**About the data.** The [ULB credit-card dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
holds two days of European card payments from 2013. For privacy, the bank turned the original
details into 28 anonymous numbers (`V1`–`V28`, made with PCA). Only `Amount` and `Time` are left
as they were.

---

## Results

Tested on 56,962 transactions the models never saw (98 of them fraud), threshold 0.5:

| Model | Catches (recall) | Correct when it flags (precision) | F1 | False alarms | PR-AUC |
|---|---|---|---|---|---|
| **Random Forest** ✅ | 0.82 | 0.82 | **0.82** | 17 | 0.87 |
| Gradient Boosting | 0.90 | 0.11 | 0.19 | 746 | 0.69 |
| AdaBoost | 0.91 | 0.05 | 0.10 | 1,598 | 0.79 |
| Hard voting (2 of 3 agree) | 0.90 | 0.14 | 0.24 | 545 | – |
| Soft voting (average score) | 0.88 | 0.44 | 0.59 | 110 | 0.86 |

*PR-AUC sums up precision and recall over every possible threshold (1.0 is perfect). It is much stricter than accuracy or ROC-AUC when fraud is this rare. Hard voting only gives yes/no answers, so it has none.*

**Random Forest wins** because it balances both questions. The other two catch slightly more
fraud but raise hundreds of false alarms, which would mean blocking many honest customers.
Combining the models didn't beat Random Forest alone, because the other two make the same kind
of mistake.

### Is it just a lucky split?

A test set with 98 frauds is small: each missed fraud moves recall by about one point. So
[`06_improved_evaluation.py`](iteration_2_ulb/notebooks/06_improved_evaluation.py) checks the
Random Forest more strictly:

- **5-fold cross-validation** on the training data: F1 0.84 ± 0.03 (precision 0.88 ± 0.03, recall 0.80 ± 0.06). The test-set result sits inside that range.
- **Threshold chosen on validation data, never on the test set:** of 0.05, 0.10, … 0.95, the best was **0.55**. On the test set that is only slightly better than 0.5 (F1 0.84 against 0.83: 4 fewer false alarms, 1 more missed fraud), so the deployed model keeps 0.5. Moving the threshold trades one error for the other: at 0.3 the model catches 86% of fraud with 32 false alarms, at 0.7 it catches 76% with 7.
- **Calibration:** because SMOTE trains on 50% fraud, the average fraud score is 0.0047 against a real fraud rate of 0.0017. Isotonic calibration brings it to 0.0019.
- **No leakage:** the scaler is fitted after the split, on training rows only. Retraining that way gave the exact same score for all 56,962 test transactions (tree models don't depend on scale, and SMOTE made the same synthetic frauds).

---

## The dashboard

The model's inputs are 28 anonymous numbers, so nobody can type a transaction in by hand.
Instead the [dashboard](https://fraudlens-app.streamlit.app/) runs the models on
**real transactions from the test set**, where the right answer is known, and shows exactly
what happened:

- **Transaction monitor:** every transaction with its fraud score, the verdict, and whether
  it was really fraud: ✅ caught, ❌ missed, ⚠️ false alarm.
- **Inspect a transaction:** what each model thinks about one transaction.
- **Model comparison:** all models side by side, with a threshold slider to see the trade-off
  between catching fraud and raising false alarms.
- **Upload a CSV:** check your own file in the same format as `creditcard.csv`.

It is built with [Streamlit](https://streamlit.io), so the whole project, model and website,
is plain Python.

---

## The API

A FastAPI service offers the same model as JSON. Every request is validated with Pydantic:
a missing or non-numeric field gets a `422` response that names it.

| Route | What it does |
|---|---|
| `POST /predict` | Random Forest verdict and fraud probability for one transaction |
| `POST /compare` | All three models and both ensembles for one transaction |
| `GET /health` | Health check |
| `GET /docs` | Interactive documentation |

Try it from `iteration_2_ulb/backend` while the API is running (see [Run it yourself](#run-it-yourself)).
This sends one of the bundled real fraud cases:

```bash
python -c "import json; print(json.dumps(json.load(open('sample_transactions.json'))[2]['data']))" \
  | curl -s -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d @-
```

```json
{"prediction":"fraud","confidence":0.97}
```

`confidence` is the model's fraud probability, from 0 to 1.

---

## Run it yourself

You need Python 3.11 or newer.

```bash
# Dashboard (opens in your browser)
pip install -r iteration_2_ulb/dashboard/requirements.txt
streamlit run iteration_2_ulb/dashboard/streamlit_app.py
```

```bash
# API: interactive docs at http://127.0.0.1:5000/docs
cd iteration_2_ulb/backend
pip install -r requirements.txt
uvicorn app:app --port 5000
```

```bash
# Tests (also run by GitHub Actions on every push)
cd iteration_2_ulb/backend
pip install -r requirements-dev.txt
pytest
```

To retrain the models, download `creditcard.csv` from
[Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into `iteration_2_ulb/data/raw/`, then:

```bash
pip install -r iteration_2_ulb/notebooks/requirements.txt
python iteration_2_ulb/notebooks/02_preprocess.py     # split, then scale
python iteration_2_ulb/notebooks/03_train_models.py   # SMOTE + train (the slow step: 10-20 minutes)
python iteration_2_ulb/notebooks/05_evaluate.py       # writes reports/metrics.json
```

---

## What's in this repository

```
FraudLens/
├── iteration_1_fraud_data/     First attempt (a different dataset). A documented dead end:
│                               recall got stuck at 53%, so I switched datasets.
├── iteration_2_ulb/            The final system
│   ├── notebooks/              Training pipeline: 02 prepare → 03 train → 04 combine → 05 evaluate,
│   │                           06 stricter evaluation, 07 dashboard sample
│   ├── models/                 The trained models and scaler (.pkl files)
│   ├── reports/                metrics.json and the stricter evaluation results
│   ├── backend/                FastAPI service + shared scoring code + tests
│   ├── dashboard/              Streamlit website + tests
│   └── data/                   demo/ holds the dashboard sample; creditcard.csv goes in raw/
├── docs/images/                Screenshot for this README
└── PROJECT_GUIDE.md            How every part works, and why
```

**Further reading:**
- [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md): architecture, design decisions and full results.
- [`iteration_2_ulb/NOTES.md`](iteration_2_ulb/NOTES.md): my reasoning at each step.
- [`iteration_1_fraud_data/Notes.md`](iteration_1_fraud_data/Notes.md): the first attempt, and why it hit a wall.

---

## Limitations

- Scores are a ranking, not exact probabilities: SMOTE trains on 50% fraud, so they run high.
- The data is from 2013, and fraud patterns change over time.
- The anonymous PCA inputs mean the model can't explain *why* a payment looks suspicious.
- The API is a demo: CORS is open by default and there is no authentication.

## Built with

Python · pandas · scikit-learn · imbalanced-learn · FastAPI · Pydantic · Streamlit · pytest · GitHub Actions

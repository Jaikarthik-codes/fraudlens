"""
05 - Final evaluation on the untouched test set.

Scores all five detectors (three models, two ensembles) on test.csv and saves
the results to reports/metrics.json. The dashboard's "Model comparison" tab
reads its numbers from that file, so they always match the saved models.
"""
import json

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from common import REPORTS_DIR, TEST_FILE, load_models, load_split

X_test, y_test = load_split(TEST_FILE)
models = load_models()

# predict() flags fraud when the fraud probability is above 0.5
predictions = {name: model.predict(X_test) for name, model in models.items()}
probabilities = {name: model.predict_proba(X_test)[:, 1] for name, model in models.items()}

# The two ensembles from 04_ensemble.py
predictions["hard_voting"] = (sum(predictions[name] for name in models) >= 2).astype(int)
probabilities["soft_voting"] = sum(probabilities[name] for name in models) / len(models)
predictions["soft_voting"] = (probabilities["soft_voting"] >= 0.5).astype(int)


def evaluate(y_true, y_pred, scores=None):
    """Counts and metrics for one detector. AUCs need scores, so hard voting has none.

    Values are stored unrounded: rounding here and again for display can give the
    wrong last digit (an F1 of 0.58503 saved as 0.5850 would then show as 0.58).
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    result = {
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "caught": int(tp),
        "missed": int(fn),
        "false_alarms": int(fp),
        "cleared": int(tn),
    }
    if scores is not None:
        # ROC-AUC looks excellent for almost any model when fraud is 0.17%.
        # PR-AUC (average precision) is much stricter, so both are reported.
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
        result["pr_auc"] = float(average_precision_score(y_true, scores))
    return result


report = {
    "test_set": {"transactions": len(y_test), "frauds": int(y_test.sum())},
    "threshold": 0.5,
    "detectors": {
        name: evaluate(y_test, predictions[name], probabilities.get(name)) for name in predictions
    },
}

print(pd.DataFrame.from_dict(report["detectors"], orient="index").round(4).to_string())

REPORTS_DIR.mkdir(exist_ok=True)
out = REPORTS_DIR / "metrics.json"
out.write_text(json.dumps(report, indent=2) + "\n")
print(f"\nSaved {out.relative_to(REPORTS_DIR.parent)}")

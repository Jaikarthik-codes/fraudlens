"""
04 - Does combining the three models beat the best single model?

Loads the models saved by 03_train_models.py and the untouched test set, then tries:
    hard voting: fraud if at least 2 of the 3 models say fraud
    soft voting: fraud if the average of the 3 fraud probabilities is 0.5 or more
"""
from sklearn.metrics import classification_report, confusion_matrix

from common import TEST_FILE, load_models, load_split

X_test, y_test = load_split(TEST_FILE)
models = load_models()

votes = sum(model.predict(X_test) for model in models.values())
hard_vote = (votes >= 2).astype(int)

average = sum(model.predict_proba(X_test)[:, 1] for model in models.values()) / len(models)
soft_vote = (average >= 0.5).astype(int)

for title, predictions in [
    ("Random Forest alone", models["random_forest"].predict(X_test)),
    ("Hard voting (2 of 3)", hard_vote),
    ("Soft voting (average probability)", soft_vote),
]:
    print(f"=== {title} ===")
    print(confusion_matrix(y_test, predictions))
    print(classification_report(y_test, predictions, digits=3))

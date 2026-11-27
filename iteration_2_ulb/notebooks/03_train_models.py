"""
03 - Train the three models on SMOTE-balanced training data and save them.

Reads data/processed/train.csv (made by 02_preprocess.py) and writes
models/rf_model.pkl, gb_model.pkl and ada_model.pkl.
The test set is not used here: 04 and 05 evaluate the saved models.
"""
import time

import joblib
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier

from common import MODEL_FILES, SEED, TRAIN_FILE, load_split

X_train, y_train = load_split(TRAIN_FILE)
print("Before SMOTE:", y_train.value_counts().to_dict())

# SMOTE creates synthetic frauds between real ones until both classes are the same size.
# Training data only: the test set must keep the real 0.17% fraud rate.
X_balanced, y_balanced = SMOTE(random_state=SEED).fit_resample(X_train, y_train)
print("After SMOTE: ", y_balanced.value_counts().to_dict())

models = {
    "random_forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
    "gradient_boosting": GradientBoostingClassifier(n_estimators=100, random_state=SEED),
    "adaboost": AdaBoostClassifier(n_estimators=100, random_state=SEED),
}

for name, model in models.items():
    start = time.perf_counter()
    model.fit(X_balanced, y_balanced)
    # compress=3 shrinks the Random Forest file from about 16 MB to under 5 MB; joblib.load reads it as usual
    joblib.dump(model, MODEL_FILES[name], compress=3)
    print(f"{name}: trained in {time.perf_counter() - start:.0f}s, saved to models/{MODEL_FILES[name].name}")

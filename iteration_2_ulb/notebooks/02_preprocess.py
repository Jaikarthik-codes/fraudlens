"""
02 - Prepare the data: split first, then scale.

Reads data/raw/creditcard.csv and writes:
    data/processed/train.csv   80% of the rows, for training (394 frauds)
    data/processed/test.csv    20% of the rows, kept unseen until evaluation (98 frauds)
    models/scaler.pkl          the scaler the API and the dashboard use on new transactions
"""
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from common import MODELS_DIR, SEED, TEST_FILE, TEST_SIZE, TRAIN_FILE, load_raw

df = load_raw()
X = df.drop(columns="Class")
y = df["Class"]

# Step 1: split FIRST. stratify=y keeps the 0.17% fraud rate in both parts.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
)
print(f"Train: {len(X_train):,} rows, {int(y_train.sum())} frauds")
print(f"Test:  {len(X_test):,} rows, {int(y_test.sum())} frauds")

# Step 2: fit the scaler on the TRAINING rows only, then apply it to both parts.
# Fitting it on all rows would let the test set's mean and spread leak into training.
# V1-V28 already come out of PCA, so only Amount and Time need scaling.
scaler = StandardScaler().fit(X_train[["Amount", "Time"]])
joblib.dump(scaler, MODELS_DIR / "scaler.pkl")


def scale(features):
    """Swap raw Amount and Time for scaled_Amount and scaled_Time (the column order the models use)."""
    out = features.drop(columns=["Amount", "Time"])
    out[["scaled_Amount", "scaled_Time"]] = scaler.transform(features[["Amount", "Time"]])
    return out


# Step 3: save both parts. SMOTE is applied later, in 03, to the training part only.
TRAIN_FILE.parent.mkdir(parents=True, exist_ok=True)
scale(X_train).assign(Class=y_train).to_csv(TRAIN_FILE, index=False)
scale(X_test).assign(Class=y_test).to_csv(TEST_FILE, index=False)
print(f"Saved {TRAIN_FILE.name}, {TEST_FILE.name} and scaler.pkl")

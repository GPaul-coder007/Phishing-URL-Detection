import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

# ── 1. Load your dataset ────────────────────────────────────────────────────
# Change this to your actual dataset filename
DATASET_FILE = "phishing.csv"      # ← change if needed
LABEL_COLUMN = "class"            # ← change if needed (-1 = phishing, 1 = legit)

if not os.path.exists(DATASET_FILE):
    raise FileNotFoundError(
        f"Dataset '{DATASET_FILE}' not found.\n"
        "Please place your dataset CSV in the same folder as this script.\n"
        "If it has a different name, update DATASET_FILE at the top of this script."
    )

df = pd.read_csv(DATASET_FILE)
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Columns: {list(df.columns)}")

# ── 2. Split features and label ─────────────────────────────────────────────
if LABEL_COLUMN not in df.columns:
    raise ValueError(
        f"Label column '{LABEL_COLUMN}' not found in dataset.\n"
        f"Available columns: {list(df.columns)}\n"
        "Update LABEL_COLUMN at the top of this script."
    )

X = df.drop([LABEL_COLUMN, 'Index'], axis=1).values
y = df[LABEL_COLUMN].values

# XGBoost requires labels 0 and 1 (not -1 and 1)
# Convert if needed
if set(np.unique(y)) == {-1, 1}:
    y = np.where(y == 1, 1, 0)
    print("Labels converted from {-1, 1} to {0, 1}")

print(f"Features shape: {X.shape}")
print(f"Label distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

# ── 3. Train/test split ──────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 4. Train XGBoost model ───────────────────────────────────────────────────
print("\nTraining XGBClassifier...")
model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)
model.fit(X_train, y_train)

# ── 5. Evaluate ──────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc * 100:.2f}%")

# ── 6. Save the model CORRECTLY ──────────────────────────────────────────────
joblib.dump(model, "model.joblib")
print("\n✅ model.joblib saved successfully!")

# ── 7. Verify it loads and works ─────────────────────────────────────────────
loaded = joblib.load("model.joblib")
import inspect
assert not inspect.isclass(loaded), "ERROR: Saved a class, not an instance!"
test_input = np.ones((1, X.shape[1]))
result = loaded.predict(test_input)
print(f"✅ Verification passed. Sample prediction: {result}")
print("\nYou can now run app.py normally.")
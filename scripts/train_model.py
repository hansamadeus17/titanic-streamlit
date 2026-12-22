"""Latih 3 eksperimen Random Forest (sama seperti notebook) lalu simpan."""
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent.parent
NUMERIC = ["Age", "Fare", "SibSp", "Parch"]
CATEGORICAL = ["Pclass", "Sex", "Embarked"]

df = pd.read_csv(ROOT / "data" / "titanic_train.csv")
X, y = df[NUMERIC + CATEGORICAL], df["Survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)
X_train, X_test = X_train.copy(), X_test.copy()

# imputasi: hanya dari data training
for col in NUMERIC + CATEGORICAL:
    fill = (X_train[col].median() if col in NUMERIC
            else X_train[col].mode()[0])
    X_train[col] = X_train[col].fillna(fill)
    X_test[col] = X_test[col].fillna(fill)

# batas atas Fare (IQR), hanya dari data training
q1, q3 = X_train["Fare"].quantile([0.25, 0.75])
fare_limit = q3 + 1.5 * (q3 - q1)


def encode(data):
    data = data.astype({"Pclass": str})
    return pd.get_dummies(data, columns=CATEGORICAL, dtype=int)


columns = encode(X_train).columns
experiments = {"A: Baseline": (False, False),
               "B: Fare capped": (True, False),
               "C: Fare capped + oversampling": (True, True)}
models, results, matrices = {}, [], {}
for name, (cap, balance) in experiments.items():
    Xtr, Xte, ytr = X_train.copy(), X_test.copy(), y_train
    if cap:
        Xtr["Fare"] = Xtr["Fare"].clip(upper=fare_limit)
        Xte["Fare"] = Xte["Fare"].clip(upper=fare_limit)
    Xtr = encode(Xtr).reindex(columns=columns, fill_value=0)
    Xte = encode(Xte).reindex(columns=columns, fill_value=0)
    if balance:
        Xtr, ytr = RandomOverSampler(random_state=42).fit_resample(Xtr, ytr)
    model = RandomForestClassifier(
        n_estimators=200, max_features="sqrt", min_samples_leaf=2,
        random_state=42, n_jobs=-1).fit(Xtr, ytr)
    pred = model.predict(Xte)
    models[name] = (model, cap)
    matrices[name] = confusion_matrix(y_test, pred)
    results.append({
        "Experiment": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Balanced accuracy": balanced_accuracy_score(y_test, pred),
        "Survived precision": precision_score(y_test, pred),
        "Survived recall": recall_score(y_test, pred),
        "Survived F1": f1_score(y_test, pred),
        "Macro F1": f1_score(y_test, pred, average="macro")})

(ROOT / "models").mkdir(exist_ok=True)
joblib.dump({"models": models, "columns": list(columns),
             "fare_limit": fare_limit, "matrices": matrices,
             "results": pd.DataFrame(results)},
            ROOT / "models" / "titanic.joblib")
print(pd.DataFrame(results).round(3).to_string(index=False))

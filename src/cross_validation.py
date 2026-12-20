"""Validation croisée à 5 plis : un score plus fiable qu'un seul découpage train/test."""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "data" / "processed" / "clean_data.csv")
X = data.drop(columns=["network_status"])
y = data["network_status"]

models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42),
    "SVM": Pipeline([("scaler", StandardScaler()), ("classifier", SVC(kernel="rbf", C=1.0))]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="f1_macro")
    rows.append({"Model": name, "F1 moyen": scores.mean(), "Ecart-type": scores.std()})

df = pd.DataFrame(rows).sort_values("F1 moyen", ascending=False)
print("\nVALIDATION CROISEE (5 plis, F1 macro)")
print(df.round(3).to_string(index=False))
df.to_csv(ROOT / "results" / "cross_validation.csv", index=False)

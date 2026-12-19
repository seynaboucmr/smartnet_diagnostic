"""Entraînement et comparaison de trois modèles de classification."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

pd.set_option("display.width", 200)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

# 1. Chargement des données déjà séparées par preprocess.py
train = pd.read_csv(PROC / "train.csv")
test = pd.read_csv(PROC / "test.csv")

X_train = train.drop(columns=["network_status"])
y_train = train["network_status"]
X_test = test.drop(columns=["network_status"])
y_test = test["network_status"]
print("Entraînement :", X_train.shape, "| Test :", X_test.shape)

# 2. Définition des trois modèles
models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(kernel="rbf", C=1.0, random_state=42)),
    ]),
}

# 3. Entraînement et évaluation
results = []
trained = {}
for name, model in models.items():
    print("\n" + "=" * 45)
    print("ENTRAINEMENT :", name)
    print("=" * 45)

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, average="macro", zero_division=0),
        "Recall": recall_score(y_test, pred, average="macro", zero_division=0),
        "F1-score": f1_score(y_test, pred, average="macro", zero_division=0),
    })
    trained[name] = model

    print(classification_report(y_test, pred, zero_division=0))

# 4. Comparaison
results_df = pd.DataFrame(results).sort_values(by="F1-score", ascending=False)
print("\nCOMPARAISON DES MODELES")
print(results_df.round(3).to_string(index=False))
results_df.to_csv(RESULTS / "model_comparison.csv", index=False)

# 5. Sauvegarde du meilleur modèle
best_name = results_df.iloc[0]["Model"]
best_model = trained[best_name]
print("\nMeilleur modèle :", best_name)
joblib.dump(best_model, MODELS / "network_model.pkl")
print("Modèle sauvegardé dans models/network_model.pkl")

# 6. Matrice de confusion du meilleur modèle
pred = best_model.predict(X_test)
labels = best_model.classes_
cm = confusion_matrix(y_test, pred, labels=labels)
fig, ax = plt.subplots(figsize=(10, 7))
ConfusionMatrixDisplay(cm, display_labels=labels).plot(
    ax=ax, cmap="Blues", xticks_rotation=30)
plt.title(f"SmartNet Diagnostic - Matrice de confusion ({best_name})")
plt.tight_layout()
plt.savefig(RESULTS / "confusion_matrix.png", dpi=150)
plt.close()

# 7. Graphique de comparaison
results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1-score"]
].plot(kind="bar", figsize=(11, 6))
plt.title("Comparaison des performances des modèles")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(RESULTS / "model_comparison.png", dpi=150)
plt.close()

print("\nEntraînement terminé. Graphiques dans results/")
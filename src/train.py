
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. CHARGEMENT DES DONNEES
# ==========================================

data = pd.read_csv("data/network_data.csv")

print("Dataset chargé avec succès !")
print("Dimensions :", data.shape)

# ==========================================
# 2. SEPARATION DES VARIABLES
# ==========================================

X = data.drop(columns=["network_status"])
y = data["network_status"]

# ==========================================
# 3. SEPARATION TRAIN / TEST
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDonnées d'entraînement :", X_train.shape)
print("Données de test :", X_test.shape)

# ==========================================
# 4. DEFINITION DES MODELES
# ==========================================

models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=10,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            probability=True,
            random_state=42
        ))
    ])
}

# ==========================================
# 5. ENTRAINEMENT ET EVALUATION
# ==========================================

results = []
trained_models = {}

for name, model in models.items():

    print("\n" + "=" * 45)
    print("ENTRAINEMENT :", name)
    print("=" * 45)

    # Entraînement
    model.fit(X_train, y_train)

    # Prédictions
    predictions = model.predict(X_test)

    # Calcul des métriques
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    })

    trained_models[name] = model

    print("Accuracy :", round(accuracy, 4))
    print("Precision :", round(precision, 4))
    print("Recall :", round(recall, 4))
    print("F1-score :", round(f1, 4))

    print("\nRapport de classification :")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

# ==========================================
# 6. COMPARAISON DES MODELES
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1-score",
    ascending=False
)

print("\nCOMPARAISON DES MODELES")
print(results_df.to_string(index=False))

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

# ==========================================
# 7. SELECTION DU MEILLEUR MODELE
# ==========================================

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nMeilleur modèle :", best_model_name)

# ==========================================
# 8. SAUVEGARDE DU MODELE
# ==========================================

joblib.dump(
    best_model,
    "models/network_model.pkl"
)

print("Modèle sauvegardé avec succès !")

# ==========================================
# 9. MATRICE DE CONFUSION
# ==========================================

best_predictions = best_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=best_model.classes_
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=best_model.classes_
)

fig, ax = plt.subplots(figsize=(10, 7))

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=30
)

plt.title("SmartNet Diagnostic - Matrice de confusion")
plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png",
    dpi=300
)

plt.close()

# ==========================================
# 10. COMPARAISON GRAPHIQUE
# ==========================================

results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1-score"]
].plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Comparaison des performances des modèles")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    "results/model_comparison.png",
    dpi=300
)

plt.close()

print("\nEntraînement terminé avec succès !")
print("Consulte le dossier results/ pour les graphiques.")

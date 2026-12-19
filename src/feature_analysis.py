"""Importance des variables du modèle retenu."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
model = joblib.load(ROOT / "models" / "network_model.pkl")

if not hasattr(model, "feature_importances_"):
    raise SystemExit("Ce modèle n'expose pas d'importance des variables "
                     "(c'est le cas du SVM).")

importance_df = pd.DataFrame({
    "Feature": model.feature_names_in_,
    "Importance": model.feature_importances_,
}).sort_values(by="Importance", ascending=False)

print("\nIMPORTANCE DES VARIABLES")
print(importance_df.round(3).to_string(index=False))

plt.figure(figsize=(9, 5))
plt.barh(importance_df["Feature"], importance_df["Importance"])
plt.xlabel("Importance")
plt.ylabel("Variables réseau")
plt.title("Importance des variables - Random Forest")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(ROOT / "results" / "feature_importance.png", dpi=150)
plt.close()

print("\nGraphique enregistré dans results/feature_importance.png")
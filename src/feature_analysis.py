
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Charger le modèle entraîné
model = joblib.load("models/network_model.pkl")

# Récupérer les noms des variables
features = [
    "latency",
    "packet_loss",
    "bandwidth",
    "jitter",
    "availability"
]

# Extraire l'importance des variables
importance = model.feature_importances_

# Créer un tableau
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

# Trier les variables
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nIMPORTANCE DES VARIABLES")
print(importance_df.to_string(index=False))

# Générer un graphique
plt.figure(figsize=(9, 5))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Variables réseau")
plt.title("Importance des variables - Random Forest")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig("results/feature_importance.png")
plt.show()

print("\nGraphique sauvegardé dans results/feature_importance.png")

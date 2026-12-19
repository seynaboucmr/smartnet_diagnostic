"""Analyse exploratoire : on regarde les données avant de modéliser."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
sns.set_theme(style="whitegrid")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

data = pd.read_csv(ROOT / "data" / "processed" / "clean_data.csv")

print("=" * 50)
print("SMARTNET DIAGNOSTIC - EXPLORATION DES DONNEES")
print("=" * 50)

print("\n1. DIMENSIONS DU DATASET")
print(data.shape)

print("\n2. APERCU DES DONNEES")
print(data.head())

print("\n3. VALEURS MANQUANTES")
print(data.isnull().sum())

print("\n4. STATISTIQUES DESCRIPTIVES")
print(data.describe().round(2))

print("\n5. STATISTIQUES MOYENNES PAR ETAT")
print(data.groupby("network_status").mean().round(2))

print("\n6. REPARTITION DES CLASSES")
print(data["network_status"].value_counts())

# Graphique 1 : répartition des classes
plt.figure(figsize=(10, 5))
sns.countplot(data=data, x="network_status", hue="network_status",
              palette="viridis", legend=False)
plt.title("Répartition des états du réseau")
plt.xlabel("État du réseau")
plt.ylabel("Nombre d'observations")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(RESULTS / "class_distribution.png", dpi=150)
plt.close()

# Graphique 2 : matrice de corrélation
plt.figure(figsize=(10, 7))
correlation = data.drop(columns=["network_status"]).corr()
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Matrice de corrélation des paramètres réseau")
plt.tight_layout()
plt.savefig(RESULTS / "correlation_matrix.png", dpi=150)
plt.close()

# Graphique 3 : latence selon l'état
plt.figure(figsize=(10, 5))
sns.boxplot(data=data, x="network_status", y="latency", hue="network_status",
            palette="Set2", legend=False)
plt.title("Distribution de la latence selon l'état du réseau")
plt.xlabel("État du réseau")
plt.ylabel("Latence (ms)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(RESULTS / "latency_distribution.png", dpi=150)
plt.close()

print("\nExploration terminée. Graphiques enregistrés dans results/")
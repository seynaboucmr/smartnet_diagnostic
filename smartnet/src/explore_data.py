
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Configuration des graphiques
sns.set_theme(style="whitegrid")

# Chargement du dataset
data = pd.read_csv("data/network_data.csv")

print("=" * 50)
print("SMARTNET DIAGNOSTIC - EXPLORATION DES DONNEES")
print("=" * 50)

# 1. Dimensions du dataset
print("\n1. DIMENSIONS DU DATASET")
print(data.shape)

# 2. Aperçu des données
print("\n2. APERCU DES DONNEES")
print(data.head())

# 3. Informations générales
print("\n3. INFORMATIONS GENERALES")
data.info()

# 4. Valeurs manquantes
print("\n4. VALEURS MANQUANTES")
print(data.isnull().sum())

# 5. Doublons
print("\n5. DOUBLONS")
print("Nombre de doublons :", data.duplicated().sum())

# 6. Statistiques descriptives
print("\n6. STATISTIQUES DESCRIPTIVES")
print(data.describe())

# 7. Répartition des classes
print("\n7. REPARTITION DES CLASSES")
print(data["network_status"].value_counts())

# Création du dossier results
os.makedirs("results", exist_ok=True)

# 8. Graphique de répartition
plt.figure(figsize=(10, 5))
sns.countplot(
    data=data,
    x="network_status",
    hue="network_status",
    palette="viridis",
    legend=False
)
plt.title("Répartition des états du réseau")
plt.xlabel("État du réseau")
plt.ylabel("Nombre d'observations")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("results/class_distribution.png")
plt.show()

# 9. Matrice de corrélation
plt.figure(figsize=(10, 7))
correlation = data.drop(columns=["network_status"]).corr()
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Matrice de corrélation des paramètres réseau")
plt.tight_layout()
plt.savefig("results/correlation_matrix.png")
plt.show()

# 10. Distribution de la latence par catégorie
plt.figure(figsize=(10, 5))
sns.boxplot(
    data=data,
    x="network_status",
    y="latency",
    hue="network_status",
    palette="Set2",
    legend=False
)
plt.title("Distribution de la latence selon l'état du réseau")
plt.xlabel("État du réseau")
plt.ylabel("Latence (ms)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("results/latency_distribution.png")
plt.show()

print("\nExploration terminée avec succès !")
print("Graphiques enregistrés dans le dossier results/")

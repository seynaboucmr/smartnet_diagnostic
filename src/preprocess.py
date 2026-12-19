"""Prétraitement : contrôle qualité puis séparation entraînement / test.

Entrée  : data/raw/network_data.csv
Sorties : data/processed/clean_data.csv, train.csv (80 %), test.csv (20 %)
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "network_data.csv"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

data = pd.read_csv(RAW)
print("Dimensions brutes :", data.shape)

# 1. Nettoyage : doublons et valeurs manquantes
n_dup = data.duplicated().sum()
n_nan = data.isnull().sum().sum()
data = data.drop_duplicates().dropna().reset_index(drop=True)
print(f"Doublons supprimés : {n_dup} | Valeurs manquantes supprimées : {n_nan}")

# 2. Contrôle de cohérence physique
assert (data.drop(columns="network_status") >= 0).all().all(), "valeur négative"
assert data["packet_loss"].max() <= 100 and data["availability"].max() <= 100

data.to_csv(OUT / "clean_data.csv", index=False)

# 3. Séparation 80 % / 20 %, stratifiée
X = data.drop(columns="network_status")
y = data["network_status"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
train = X_train.assign(network_status=y_train)
test = X_test.assign(network_status=y_test)
train.to_csv(OUT / "train.csv", index=False)
test.to_csv(OUT / "test.csv", index=False)

print("Entraînement :", train.shape, "| Test :", test.shape)
print("\nClasses (train) :\n", train["network_status"].value_counts())
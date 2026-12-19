"""Génération du dataset synthétique SmartNet Diagnostic.

Chaque état réseau est décrit par des lois normales (moyenne, écart-type)
qui SE CHEVAUCHENT d'un état à l'autre, pour imiter l'incertitude des
mesures réelles. Les valeurs sont ensuite bornées à des limites physiques.
"""
import os
import numpy as np
import pandas as pd

np.random.seed(42)          # reproductibilité
SAMPLES = 500               # mesures par état

# (moyenne, écart-type) pour chaque variable et chaque état
PROFILES = {
    "Normal":             dict(latency=(30, 15),  packet_loss=(0.5, 0.5), bandwidth=(60, 20),  jitter=(6, 4),   availability=(99.0, 0.8)),
    "Congestion":         dict(latency=(150, 60), packet_loss=(3, 2),     bandwidth=(88, 8),   jitter=(35, 18), availability=(95.0, 3.0)),
    "High_Latency":       dict(latency=(250, 90), packet_loss=(1, 0.8),   bandwidth=(50, 22),  jitter=(14, 8),  availability=(98.5, 1.0)),
    "Packet_Loss":        dict(latency=(70, 35),  packet_loss=(12, 6),    bandwidth=(45, 22),  jitter=(28, 14), availability=(94.0, 3.5)),
    "Connectivity_Issue": dict(latency=(500, 220), packet_loss=(65, 22),  bandwidth=(2, 2),    jitter=(90, 40), availability=(30, 22)),
}
LIMITS = dict(latency=(1, 1500), packet_loss=(0, 100), bandwidth=(0, 100),
              jitter=(0, 200), availability=(0, 100))

frames = []
for status, params in PROFILES.items():
    df = pd.DataFrame({
        var: np.random.normal(mu, sigma, SAMPLES) for var, (mu, sigma) in params.items()
    })
    for var, (lo, hi) in LIMITS.items():
        df[var] = df[var].clip(lo, hi)       # pas de valeurs impossibles
    df["network_status"] = status
    frames.append(df)

data = pd.concat(frames, ignore_index=True)
data = data.sample(frac=1, random_state=42).reset_index(drop=True)
data = data.round(2)

os.makedirs("data", exist_ok=True)
data.to_csv("data/network_data.csv", index=False)

print("Dataset généré avec succès !")
print("Nombre total de mesures :", len(data))
print("\nRépartition des classes :")
print(data["network_status"].value_counts())
print("\nAperçu du dataset :")
print(data.head())

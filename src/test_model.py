"""Test du modèle sur de nouvelles situations réseau, avec score de confiance."""
from pathlib import Path

import joblib
import pandas as pd

pd.set_option("display.width", 200)

ROOT = Path(__file__).resolve().parents[1]
model = joblib.load(ROOT / "models" / "network_model.pkl")

cases = [
    ("Réseau sain",               dict(latency=25,  packet_loss=0.3, bandwidth=60, jitter=5,   availability=99.5)),
    ("Congestion probable",       dict(latency=150, packet_loss=3,   bandwidth=90, jitter=35,  availability=95)),
    ("Latence élevée",            dict(latency=300, packet_loss=0.5, bandwidth=50, jitter=15,  availability=98.5)),
    ("Perte de paquets",          dict(latency=60,  packet_loss=15,  bandwidth=45, jitter=30,  availability=93)),
    ("Coupure de connectivité",   dict(latency=600, packet_loss=70,  bandwidth=1,  jitter=100, availability=20)),
    ("Cas ambigu (frontière)",    dict(latency=200, packet_loss=2,   bandwidth=70, jitter=22,  availability=97)),
]

X_new = pd.DataFrame([values for _, values in cases])
predictions = model.predict(X_new)
probas = model.predict_proba(X_new)   # probabilité de chaque classe

for (title, values), pred, p in zip(cases, predictions, probas):
    print(f"\n{title}")
    print("  Mesures    :", values)
    print(f"  Diagnostic : {pred}  (confiance {p.max():.0%})")
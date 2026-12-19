
import joblib
import pandas as pd

# Charger le modèle
model = joblib.load("models/network_model.pkl")

# Créer de nouvelles observations réseau
new_data = pd.DataFrame([
    {
        "latency": 20,
        "packet_loss": 0.1,
        "bandwidth": 100,
        "jitter": 2,
        "availability": 99.9
    },
    {
        "latency": 40,
        "packet_loss": 0.2,
        "bandwidth": 10,
        "jitter": 5,
        "availability": 99
    },
    {
        "latency": 300,
        "packet_loss": 0.5,
        "bandwidth": 50,
        "jitter": 20,
        "availability": 95
    },
    {
        "latency": 50,
        "packet_loss": 15,
        "bandwidth": 80,
        "jitter": 10,
        "availability": 98
    },
    {
        "latency": 0,
        "packet_loss": 0,
        "bandwidth": 0,
        "jitter": 0,
        "availability": 0
    }
])

# Effectuer les prédictions
predictions = model.predict(new_data)

# Afficher les résultats
for i, prediction in enumerate(predictions):
    print(f"\nSituation réseau {i + 1}")
    print(new_data.iloc[i].to_dict())
    print("Diagnostic :", prediction)


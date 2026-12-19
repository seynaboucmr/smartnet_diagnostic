
import joblib
import pandas as pd

# Charger le modèle
model = joblib.load("models/network_model.pkl")


def diagnose_network(latency, packet_loss, bandwidth,
                     jitter, availability):

    # Vérification des valeurs
    values = [latency, packet_loss, bandwidth,
              jitter, availability]

    if any(v < 0 for v in values):
        return "Invalid_Data"

    if availability > 100 or packet_loss > 100:
        return "Invalid_Data"

    # Détection d'une absence de connectivité
    if availability == 0 or bandwidth == 0:
        return "Connectivity_Issue"

    # Prédiction par Machine Learning
    data = pd.DataFrame([{
        "latency": latency,
        "packet_loss": packet_loss,
        "bandwidth": bandwidth,
        "jitter": jitter,
        "availability": availability
    }])

    prediction = model.predict(data)[0]

    return prediction


# Tests
if __name__ == "__main__":

    result = diagnose_network(
        latency=25,
        packet_loss=0,
        bandwidth=100,
        jitter=5,
        availability=99.9
    )

    print("Diagnostic :", result)
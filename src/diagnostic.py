"""Moteur de diagnostic : mesures -> état du réseau, confiance et actions correctives."""
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["latency", "packet_loss", "bandwidth", "jitter", "availability"]
CONFIDENCE_THRESHOLD = 0.60   # en dessous, le diagnostic est signalé comme incertain

ACTIONS = {
    "Normal": [
        "Aucune action corrective nécessaire.",
        "Poursuivre la surveillance régulière du réseau.",
    ],
    "Congestion": [
        "Contrôler le taux d'utilisation des interfaces (SNMP, supervision).",
        "Identifier les flux ou équipements qui consomment le plus de bande passante.",
        "Mettre en place de la QoS pour prioriser les trafics critiques.",
        "Envisager d'augmenter la capacité du lien ou de répartir la charge.",
    ],
    "High_Latency": [
        "Utiliser traceroute pour localiser le saut où le délai augmente.",
        "Vérifier le routage et les éventuels détours de trafic.",
        "Contrôler la charge CPU et mémoire des équipements intermédiaires.",
        "Vérifier la résolution DNS et les temps de réponse des serveurs.",
    ],
    "Packet_Loss": [
        "Examiner les erreurs et rejets sur les interfaces (CRC, collisions).",
        "Vérifier les câbles, les ports et la compatibilité du duplex.",
        "Pour le Wi-Fi, rechercher des interférences ou un signal trop faible.",
        "Contrôler la valeur de MTU et la saturation des files d'attente.",
    ],
    "Connectivity_Issue": [
        "Vérifier l'état physique du lien (câble, port, alimentation).",
        "Tester la joignabilité de la passerelle par défaut avec ping.",
        "Contrôler la configuration IP (adresse, masque, DHCP) et le DNS.",
        "Vérifier les équipements intermédiaires et redémarrer l'interface si besoin.",
    ],
    "Invalid_Data": [
        "Vérifier les valeurs saisies : aucune valeur négative, pourcentages entre 0 et 100.",
    ],
}

_model = None


def get_model():
    """Charge le modèle une seule fois."""
    global _model
    if _model is None:
        _model = joblib.load(ROOT / "models" / "network_model.pkl")
    return _model


def _result(status, confidence, source, probabilities, measures, uncertain=False, note=""):
    return {
        "status": status,
        "confidence": confidence,
        "source": source,
        "probabilities": probabilities,
        "actions": ACTIONS[status],
        "uncertain": uncertain,
        "note": note,
        "measures": measures,
    }


def diagnose_network(latency, packet_loss, bandwidth, jitter, availability):
    measures = {
        "latency": float(latency),
        "packet_loss": float(packet_loss),
        "bandwidth": float(bandwidth),
        "jitter": float(jitter),
        "availability": float(availability),
    }

    # 1. Garde-fou : valeurs impossibles
    if any(v < 0 for v in measures.values()) or measures["availability"] > 100 \
            or measures["packet_loss"] > 100:
        return _result("Invalid_Data", 0.0, "validation", {}, measures, True,
                       "Valeurs hors limites physiques.")

    # 2. Règle : coupure totale (le modèle n'est pas consulté)
    if measures["availability"] == 0 or measures["bandwidth"] == 0:
        return _result("Connectivity_Issue", 1.0, "règle",
                       {"Connectivity_Issue": 1.0}, measures,
                       note="Disponibilité ou débit nul : coupure détectée par règle.")

    # 3. Prédiction par le modèle de Machine Learning
    model = get_model()
    if not hasattr(model, "predict_proba"):
        raise RuntimeError("Le modèle retenu ne fournit pas de probabilités.")
    X = pd.DataFrame([measures], columns=FEATURES)
    proba = model.predict_proba(X)[0]
    probabilities = dict(zip(model.classes_, (float(p) for p in proba)))

    ranking = sorted(probabilities, key=probabilities.get, reverse=True)
    status, second = ranking[0], ranking[1]
    confidence = probabilities[status]
    uncertain = confidence < CONFIDENCE_THRESHOLD
    note = ""
    if uncertain:
        note = (f"Confiance faible : l'état {second} est aussi possible "
                f"({probabilities[second]:.0%}).")
    return _result(status, confidence, "modèle", probabilities, measures, uncertain, note)


if __name__ == "__main__":
    r = diagnose_network(latency=85, packet_loss=18, bandwidth=12, jitter=25, availability=100)
    print("Diagnostic :", r["status"], f"(confiance {r['confidence']:.0%}, source : {r['source']})")
    if r["note"]:
        print("Remarque   :", r["note"])
    print("Probabilités :")
    for k, v in sorted(r["probabilities"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:20s} {v:.0%}")
    print("Actions proposées :")
    for i, a in enumerate(r["actions"], 1):
        print(f"  {i}. {a}")

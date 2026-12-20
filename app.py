"""SmartNet Diagnostic - interface web. Lancement : streamlit run app.py"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from collect import measure_ping  # noqa: E402
from diagnostic import diagnose_network  # noqa: E402

HISTORY = ROOT / "data" / "history.csv"
COLUMNS = ["timestamp", "latency", "packet_loss", "bandwidth", "jitter",
           "availability", "status", "confidence"]
DEFAULTS = {"latency": 25.0, "packet_loss": 0.5, "bandwidth": 60.0,
            "jitter": 5.0, "availability": 99.5, "host": "8.8.8.8"}

st.set_page_config(page_title="SmartNet Diagnostic", layout="wide")
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


# ---------- Historique ----------
def load_history():
    if HISTORY.exists():
        return pd.read_csv(HISTORY, parse_dates=["timestamp"])
    return pd.DataFrame(columns=COLUMNS)


def save_diagnostic(result, when=None):
    row = {"timestamp": (when or datetime.now()).strftime("%Y-%m-%d %H:%M:%S"),
           **result["measures"], "status": result["status"],
           "confidence": round(result["confidence"], 3)}
    HISTORY.parent.mkdir(exist_ok=True)
    pd.DataFrame([row], columns=COLUMNS).to_csv(
        HISTORY, mode="a", header=not HISTORY.exists(), index=False)


def show_result(result):
    status, conf = result["status"], result["confidence"]
    if status == "Normal":
        st.success(f"État du réseau : {status}")
    elif status in ("Connectivity_Issue", "Invalid_Data"):
        st.error(f"Anomalie détectée : {status}")
    else:
        st.warning(f"Anomalie détectée : {status}")
    c1, c2 = st.columns(2)
    c1.metric("Confiance du modèle", f"{conf:.0%}")
    c2.metric("Source de la décision", result["source"])
    if result["note"]:
        st.info(result["note"])
    if result["probabilities"]:
        st.caption("Probabilité de chaque état")
        st.bar_chart(pd.Series(result["probabilities"]))
    st.subheader("Actions proposées")
    for i, action in enumerate(result["actions"], 1):
        st.write(f"{i}. {action}")


# ---------- Pages ----------
def page_dashboard():
    st.title("Dashboard")
    history = load_history()
    c1, c2, c3 = st.columns(3)
    c1.metric("Diagnostics effectués", len(history))
    c2.metric("Dernier état", history["status"].iloc[-1] if len(history) else "-")
    anomalies = int((history["status"] != "Normal").sum()) if len(history) else 0
    c3.metric("Anomalies détectées", anomalies)

    st.subheader("Performances des modèles (jeu de test)")
    comp = ROOT / "results" / "model_comparison.csv"
    if comp.exists():
        df = pd.read_csv(comp)
        st.dataframe(df.round(3), hide_index=True)
        st.caption(f"Modèle utilisé : {df.iloc[0]['Model']}")
    else:
        st.info("Lance d'abord python src/train.py")

    data_file = ROOT / "data" / "processed" / "clean_data.csv"
    if data_file.exists():
        data = pd.read_csv(data_file)
        st.subheader("Jeu de données d'entraînement")
        st.bar_chart(data["network_status"].value_counts())
        st.caption("Moyenne des mesures par état du réseau")
        st.dataframe(data.groupby("network_status").mean().round(2))


def run_ping():
    try:
        measures = measure_ping(st.session_state.host, 10)
        for key, value in measures.items():
            st.session_state[key] = float(value)
        st.session_state.ping_msg = ("ok", "Mesures récupérées. La bande passante reste à saisir.")
    except FileNotFoundError:
        st.session_state.ping_msg = ("error", "La commande ping n'est pas disponible sur ce serveur. "
                                              "La mesure réelle fonctionne en lançant l'application en local.")
    except Exception as exc:
        st.session_state.ping_msg = ("error", f"Échec de la mesure : {exc}")



def page_diagnostic():
    st.title("Diagnostic")
    st.caption("Saisis les mesures ou récupère-les avec ping, puis lance le diagnostic.")
    c1, c2 = st.columns([3, 1])
    c1.text_input("Hôte à tester", key="host")
    c2.write("")
    c2.button("Mesurer avec ping", on_click=run_ping)
    if "ping_msg" in st.session_state:
        kind, msg = st.session_state.ping_msg
        (st.success if kind == "ok" else st.error)(msg)

    a, b = st.columns(2)
    a.number_input("Latence (ms)", min_value=0.0, step=1.0, key="latency")
    a.number_input("Perte de paquets (%)", min_value=0.0, max_value=100.0, step=0.5, key="packet_loss")
    a.number_input("Bande passante (Mbps)", min_value=0.0, step=1.0, key="bandwidth")
    b.number_input("Gigue / jitter (ms)", min_value=0.0, step=1.0, key="jitter")
    b.number_input("Disponibilité (%)", min_value=0.0, max_value=100.0, step=0.5, key="availability")

    if st.button("Diagnostiquer", type="primary"):
        result = diagnose_network(**{k: st.session_state[k] for k in
                                     ("latency", "packet_loss", "bandwidth", "jitter", "availability")})
        save_diagnostic(result)
        show_result(result)


def page_monitoring():
    st.title("Monitoring")
    if st.button("Ajouter 20 mesures de démonstration (jeu de test)"):
        sample = pd.read_csv(ROOT / "data" / "processed" / "test.csv").sample(20, random_state=None)
        now = datetime.now()
        for i, (_, row) in enumerate(sample.iterrows()):
            result = diagnose_network(row["latency"], row["packet_loss"], row["bandwidth"],
                                      row["jitter"], row["availability"])
            save_diagnostic(result, now - timedelta(minutes=20 - i))
        st.rerun()
    history = load_history()
    if history.empty:
        st.info("Aucun diagnostic enregistré. Utilise la page Diagnostic ou la démonstration.")
        return
    chart = history.set_index("timestamp")
    st.subheader("Latence (ms)")
    st.line_chart(chart["latency"])
    st.subheader("Perte de paquets (%) et gigue (ms)")
    st.line_chart(chart[["packet_loss", "jitter"]])
    st.subheader("États détectés")
    st.bar_chart(history["status"].value_counts())


def page_history():
    st.title("Historique")
    history = load_history()
    if history.empty:
        st.info("Aucun diagnostic enregistré pour le moment.")
        return
    st.dataframe(history.sort_values("timestamp", ascending=False), hide_index=True)
    st.download_button("Télécharger en CSV", history.to_csv(index=False),
                       file_name="historique_smartnet.csv")
    if st.button("Effacer l'historique"):
        HISTORY.unlink()
        st.rerun()


PAGES = {"Dashboard": page_dashboard, "Diagnostic": page_diagnostic,
         "Monitoring": page_monitoring, "Historique": page_history}
st.sidebar.title("SmartNet Diagnostic")
choice = st.sidebar.radio("Navigation", list(PAGES))
PAGES[choice]()
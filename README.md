# SmartNet Diagnostic

Système intelligent de diagnostic des anomalies réseau par Machine Learning (projet L3 Réseaux et Systèmes Informatiques, Intelligence Artificielle).

**Application en ligne :** https://smartnetdiagnostic.streamlit.app

## Présentation

À partir de cinq mesures réseau (latence, perte de paquets, bande passante, gigue, disponibilité), SmartNet Diagnostic identifie l'état du réseau parmi cinq catégories, indique son niveau de confiance et propose des actions correctives.

| État | Signification |
|---|---|
| Normal | Réseau fonctionnel |
| Congestion | Saturation ou surcharge du lien |
| High_Latency | Temps de réponse trop élevé |
| Packet_Loss | Perte de paquets |
| Connectivity_Issue | Problème de connectivité |

## Fonctionnement

1. **Collecte** : données simulées (`generate_data.py`) ou mesures réelles avec `ping` (`collect.py`).
2. **Prétraitement** : nettoyage, contrôles, séparation 80 % entraînement / 20 % test.
3. **Entraînement** : Decision Tree, Random Forest et SVM, comparés puis le meilleur est sauvegardé.
4. **Classification** : validation des mesures, règle de coupure et prédiction avec score de confiance.
5. **Recommandations** : actions correctives associées à l'état détecté.
6. **Visualisation** : application Streamlit (Dashboard, Diagnostic, Monitoring, Historique).

## Résultats

| Modèle | Accuracy (test) | F1 macro (test) | F1 macro (validation croisée 5 plis) |
|---|---|---|---|
| Random Forest | 0,964 | 0,964 | 0,974 |
| Decision Tree | 0,954 | 0,954 | 0,956 |
| SVM | 0,944 | 0,944 | 0,955 |

Le Random Forest est retenu. Rapport complet : [`docs/RapportFinal_SmartNet_Diagnostic.pdf`](docs/RapportFinal_SmartNet_Diagnostic.pdf).

## Structure du projet

```
SmartNet-Diagnostic/
├── app.py              interface Streamlit
├── src/                scripts (données, entraînement, diagnostic, collecte)
├── tests/              tests automatiques (12 tests)
├── data/               données brutes et traitées
├── models/             modèle entraîné
├── results/            graphiques et métriques
├── docs/               rapport
└── requirements.txt
```

## Lancer le projet en local

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/generate_data.py
python src/preprocess.py
python src/train.py
python -m unittest discover -s tests -v
streamlit run app.py
```

## Limites

- Les données d'entraînement sont **synthétiques** : les scores mesurent la capacité du modèle à retrouver les lois du générateur, pas à diagnostiquer un réseau réel.
- Une seule panne à la fois est détectée.
- Le bouton « Mesurer avec ping » ne fonctionne qu'en local : en ligne, la commande s'exécute sur le serveur et non sur le réseau de l'utilisateur.
- Le modèle est enregistré au format pickle : ne charger que des fichiers de confiance.

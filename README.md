# SmartNet Diagnostic

Diagnostic intelligent des pannes réseau par Machine Learning (projet L3 RSI – IA).

À partir de 5 mesures (latence, perte de paquets, bande passante, gigue, disponibilité),
le modèle identifie l'état du réseau : `Normal`, `Congestion`, `High_Latency`,
`Packet_Loss` ou `Connectivity_Issue`.


## Installation et exécution
```bash
pip install -r requirements.txt
python src/generate_data.py      # crée data/network_data.csv
python src/explore_data.py       # graphiques d'exploration -> results/
python src/train.py              # entraîne DT / RF / SVM, sauvegarde le meilleur
python src/feature_analysis.py   # importance des variables
python src/test_model.py         # test sur de nouvelles situations
```
Lancer les commandes depuis la racine du dépôt.

## Résultats (jeu de test, 500 observations)
| Modèle | Accuracy | F1 macro |
|---|---|---|
| Random Forest | 0,964 | 0,964 |
| Decision Tree | 0,954 | 0,954 |
| SVM | 0,944 | 0,944 |

Rapport complet : `docs/RapportFinal_SmartNet_Diagnostic.pdf`.
## Application en ligne

Démonstration : https://smartnetdiagnostic.streamlit.app

> En ligne, le bouton « Mesurer avec ping » n'est pas disponible : la commande
> s'exécute sur le serveur et non sur ton réseau. La mesure réelle fonctionne en local.

## Données
2 500 observations synthétiques (500 par classe), générées avec des lois normales
qui se chevauchent entre états. Elles ne représentent pas des mesures réelles.

## Limites
Données simulées, une seule panne à la fois, règles de garde-fou dans `diagnostic.py`.
Le fichier `.pkl` est un pickle : ne charger que des modèles de confiance.

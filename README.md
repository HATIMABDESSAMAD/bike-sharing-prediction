# Bike Sharing Demand Prediction

Ce projet utilise l'apprentissage automatique pour prédire la demande de vélos partagés en fonction de diverses caractéristiques temporelles et météorologiques.

## Description du Projet

Le projet analyse un dataset de partage de vélos pour prédire la demande horaire. Il utilise la régression linéaire multiple pour modéliser la relation entre les facteurs environnementaux et la demande de vélos.

## Fonctionnalités

- **Analyse exploratoire des données** : Visualisation des patterns de demande
- **Préparation des données** : Nettoyage et feature engineering
- **Modélisation** : Régression linéaire multiple avec gestion de l'autocorrélation
- **Évaluation** : Métriques de performance (R², RMSE)

## Dataset

Le dataset `hour.csv` contient les colonnes suivantes :
- **Variables temporelles** : date, saison, année, mois, heure, jour de la semaine
- **Variables météorologiques** : température, humidité, vitesse du vent, conditions météo
- **Variables cibles** : demande totale, utilisateurs occasionnels, utilisateurs enregistrés

## Prérequis

- Python 3.7+
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Installation

1. Clonez ce repository :
```bash
git clone https://github.com/VOTRE_USERNAME/bike-sharing-prediction.git
cd bike-sharing-prediction
```

2. Installez les dépendances :
```bash
pip install -r requirements.txt
```

## Utilisation

Exécutez le script principal :
```bash
python bike_sharing_prediction.py
```

Le script va :
1. Charger et analyser les données
2. Créer des visualisations des patterns de demande
3. Préparer les données pour la modélisation
4. Entraîner le modèle de régression linéaire
5. Évaluer les performances du modèle

## Structure du Projet

```
bike-sharing-prediction/
│
├── bike_sharing_prediction.py    # Script principal
├── hour.csv                      # Dataset
├── requirements.txt              # Dépendances Python
└── README.md                     # Documentation
```

## Résultats

Le modèle utilise :
- **Transformation logarithmique** de la variable cible pour normaliser la distribution
- **Variables de décalage temporel** (t-1, t-2, t-3) pour gérer l'autocorrélation
- **Variables dummy** pour les variables catégorielles
- **Split temporel** (70% train, 30% test) pour respecter la nature time-series des données

## Améliorations Futures

- Tester d'autres algorithmes (Random Forest, XGBoost)
- Ajouter la validation croisée time-series
- Implémenter des features d'ingénierie plus avancées
- Créer une interface web pour les prédictions

## Auteur

HATIM - [Votre Email] - [Votre LinkedIn]

## Licence

Ce projet est sous licence MIT - voir le fichier LICENSE pour plus de détails.
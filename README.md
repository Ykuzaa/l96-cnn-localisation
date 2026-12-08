# Débruiter la covariance d'ensemble avec un réseau de neurones (Lorenz96)

En assimilation de données par EnKF, la covariance de prévision $P_e$ est estimée avec peu de membres. Elle est donc très bruitée. La méthode classique pour la corriger est la **localisation** par la fonction de Gaspari-Cohn.

Ce dépôt teste si un réseau de neurones (un U-Net à blocs ConvNeXt) peut la remplacer :

1. **Données** : on fait tourner un EnKF à 1000 membres sur Lorenz96 (40 variables, F = 8, tout observé, R = I).
   - Cible : la covariance des 1000 membres.
   - Entrée : la covariance de 20 membres tirés parmi eux.
2. **Entraînement** du réseau à retrouver la cible à partir de l'entrée.
3. **Évaluation sur les matrices** : comparaison de l'erreur sur P avec Gaspari-Cohn.
4. **Évaluation dans le filtre** : on fait tourner un EnKF à 20 membres et on compare sa RMSE d'analyse avec P brute, Gaspari-Cohn ou le réseau. L'inflation est réglée pour chaque méthode, et L_e aussi pour Gaspari-Cohn.

Références proches :
- Wang et al. (2023, JAMES), *Convolutional Neural Network-Based Adaptive Localization for an Ensemble Kalman Filter* ;
- Lu et al. (2025, JAMES), *U-Net Kalman Filter (UNetKF)*.

## Lancer sur un datalab (Onyxia / EDITO) avec GPU

1. Lancer un service **Jupyter avec PyTorch et GPU**, en demandant un GPU (par exemple une A6000).
2. Ouvrir un terminal dans Jupyter, puis lancer :
   ```bash
   git clone <url de ce dépôt>
   cd <nom du dépôt>
   pip install -r requirements.txt
   ```
3. Ouvrir `L96_CNN.ipynb`, puis lancer *Run All*.
   - Pour un essai rapide, mettez `RAPIDE = True` dans la 3e cellule : quelques minutes, même sur CPU.
   - Les poids du réseau et les résultats (JSON) sont écrits dans `resultats/`.

## Fichiers

- `L96_CNN.ipynb` : tout le pipeline (modèle, données, réseau, entraînement, évaluations), commenté en français.
- `requirements.txt` : dépendances. `torch` est en général déjà présent dans l'image PyTorch-GPU.

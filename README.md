# Débruiter la covariance d'ensemble avec un réseau de neurones (Lorenz96)

En assimilation de données par EnKF, la covariance de prévision $P_e$ est estimée avec peu de membres. Elle est donc très bruitée. La méthode classique pour la corriger est la **localisation** par la fonction de Gaspari-Cohn.

Ce dépôt teste si un réseau de neurones peut la remplacer. Le réseau est un petit CNN (environ 19 000 paramètres) qui apprend seulement les **poids de localisation** ρ entre 0 et 1. La covariance utilisée est ρ∘P_e, comme avec Gaspari-Cohn. Un premier essai avec un ConvNeXt-UNet de 3.2 M paramètres et une sortie libre sur-apprenait.

1. **Données** : on fait tourner un EnKF à 1000 membres sur Lorenz96 (40 variables, F = 8, tout observé, R = I).
   - Cible : la covariance des 1000 membres.
   - Entrée : la covariance de 20 membres tirés parmi eux.
2. **Entraînement** du réseau pour que ρ∘P_e soit proche de la cible. Il y a de nouvelles données à chaque époque, et on garde le meilleur modèle en validation.
3. **Évaluation sur les matrices** : comparaison de l'erreur sur P avec Gaspari-Cohn.
4. **Évaluation dans le filtre** : on fait tourner un EnKF à 20 membres et on compare sa RMSE d'analyse avec P brute, Gaspari-Cohn ou le réseau. L'inflation est réglée pour chaque méthode, et L_e aussi pour Gaspari-Cohn.

Références proches :
- Wang et al. (2023, JAMES), *Convolutional Neural Network-Based Adaptive Localization for an Ensemble Kalman Filter* ;
- Lu et al. (2025, JAMES), *U-Net Kalman Filter (UNetKF)*.

## Lancer sur un datalab (Onyxia / EDITO) avec GPU

1. Lancer un service **Jupyter avec PyTorch et GPU**, en demandant un GPU (par exemple une A6000).
2. Ouvrir un terminal dans Jupyter, puis lancer :
   ```bash
   git clone https://github.com/Ykuzaa/l96-cnn-localisation.git
   cd l96-cnn-localisation
   pip install -r requirements.txt
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```
   La dernière commande doit afficher `True`. Sinon, voir la section suivante.
3. Ouvrir `L96_CNN.ipynb`, puis lancer *Run All*.
   - Pour un essai rapide, mettez `RAPIDE = True` dans la 3e cellule : quelques minutes, même sur CPU.
   - Les poids du réseau et les résultats (JSON) sont écrits dans `resultats/`.

## Si le GPU n'est pas détecté (`cuda.is_available()` vaut `False`)

En général, torch a été compilé pour une version de CUDA plus récente que le pilote de la machine. Dans ce cas, le notebook affiche *« The NVIDIA driver on your system is too old »*.

1. Lancer `nvidia-smi` et lire la « CUDA Version » en haut à droite (par exemple 12.6).
2. Réinstaller torch pour cette version, puis redémarrer le kernel :
   ```bash
   pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126
   ```
   (`cu126` pour CUDA 12.6, `cu124` pour 12.4, `cu121` pour 12.1.)

## Fichiers

- `L96_CNN.ipynb` : tout le pipeline (modèle, données, réseau, entraînement, évaluations), commenté en français.
- `requirements.txt` : dépendances, sans torch, qui doit correspondre au pilote CUDA de la machine (voir plus haut).

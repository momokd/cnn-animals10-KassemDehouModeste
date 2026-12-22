# Animals-10 : CNN de zéro et transfert d’apprentissage

Le projet compare un CNN à trois blocs et ResNet-18 avec poids ImageNet, chacun entraîné avec SGD + momentum et Adam. Le jeu [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) comporte dix classes.

## Reproduire les expériences

1. Ouvrir `notebook.ipynb` dans Google Colab (ou Jupyter avec les dépendances de `requirements.txt`). Dans Colab, choisir un GPU via **Exécution → Modifier le type d’exécution**.
2. Exécuter dans l’ordre. Le notebook récupère Animals-10 version 2 avec KaggleHub si `data/animals10/raw-img` n’existe pas. En local, ce dossier peut aussi être rempli depuis l’archive officielle : il doit contenir directement les dix sous-dossiers de classes.
3. Laisser `MODE = 'final'` pour les résultats à rendre. Les quatre essais utilisent le corpus complet, les mêmes partitions stratifiées 70/15/15, la même graine (42), des images 224 × 224, un lot de 32 et huit époques au maximum. Le scheduler réduit le taux d’apprentissage si le F1 de validation plafonne ; pas d’arrêt anticipé. Le mode debug vérifie seulement le code sur un petit sous-ensemble et ne produit pas de résultats de test.
4. Pour pouvoir reprendre après une déconnexion, choisir `SAVE_ON_DRIVE = True` avant le premier lancement et autoriser le montage. Garder le même `RUN_NAME`, le même type de GPU et les mêmes réglages en cas de reprise. Les checkpoints locaux restent hors du dépôt ; le notebook sait les régénérer.
5. Le dernier bloc recharge le meilleur checkpoint de chaque famille selon le F1 macro de validation, évalue sur les mêmes images de test, puis exporte `Animals10_resultats_a_integrer.zip`. Décompresser cette archive à la racine de ce projet et conserver le notebook exécuté si souhaité. Le README est complété automatiquement avec les mesures obtenues.

## Protocole et limites

- Les métriques macro font la moyenne sur les dix classes ; en cas de division par zéro, le score de la classe vaut 0.
- L’augmentation ne touche que l’entraînement : recadrage léger, retournement horizontal, rotation de ±8°. La validation et le test sont déterministes. La normalisation ImageNet s’applique aux deux familles.
- La base ResNet-18 (`IMAGENET1K_V1`) est gelée et ses couches BatchNorm utilisent leurs statistiques d’origine. La tête apprend dix classes. Les deux têtes ont un Dropout de 0,30.
- Le split et la correspondance des classes sont produits dans `artifacts/`, avec l’empreinte SHA-256 du manifeste. Le notebook consigne aussi le chemin ou la version fournie par KaggleHub, le nombre d’images et l’environnement réel. Aucune exclusion n’est prévue ; un fichier illisible doit être investigué et documenté.
- Les deux familles ne bénéficient pas du même préentraînement. Une seule graine et une seule partition ne démontrent pas une supériorité générale. Le split est effectué par fichier, pas par groupe d’images quasi identiques ; leur présence entre partitions reste une limite à examiner.

## Environnement d’exécution mesuré

Tesla T4 ; Python 3.13.18, PyTorch 2.14.1+cu130, Torchvision 0.29.1+cu130 et scikit-learn 1.6.1. Dataset : Kaggle, version 2 demandée (chemin sans numéro) ; 26179 images. Empreinte du manifeste et détails dans `results/environnement.json`.

## Quatre entraînements · validation

| Essai | Famille | Optimiseur | LR départ | Param. entraînables | Meilleure époque | F1 val | Durée (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | CNN | SGD | 0.0300 | 53794 | 7 | 0.4047 | 1376.4852 |
| A2 | CNN | Adam | 0.0010 | 53794 | 8 | 0.4264 | 1361.0763 |
| B1 | ResNet18 | SGD | 0.0300 | 5130 | 7 | 0.9512 | 1243.0725 |
| B2 | ResNet18 | Adam | 0.0010 | 5130 | 8 | 0.9569 | 1230.9199 |

## Deux modèles retenus · test final

| Essai | Loss | Accuracy | Préc. macro | Rappel macro | F1 macro |
| --- | --- | --- | --- | --- | --- |
| A2 | 1.4609 | 0.4991 | 0.5216 | 0.4424 | 0.4282 |
| B2 | 0.1254 | 0.9603 | 0.9612 | 0.9512 | 0.9559 |

## Analyse des résultats

**A2 (CNN + Adam)** : meilleur F1 macro de validation 0.4264 à l’époque 8/8. À cette époque, F1 train–validation = -0.0327 (train augmenté). Le F1 de test vaut 0.4282 (écart test–validation +0.0018). Classe au F1 le plus faible sur ce test : Chat (0.0956).

**B2 (ResNet18 + Adam)** : meilleur F1 macro de validation 0.9569 à l’époque 8/8. À cette époque, F1 train–validation = -0.0129 (train augmenté). Le F1 de test vaut 0.9559 (écart test–validation -0.0010). Classe au F1 le plus faible sur ce test : Vache (0.9068).

**Compromis.** B2 a le meilleur F1 macro sur ce test précis. Pour les deux essais retenus, les durées mesurées sont 1361 s (A2) et 1231 s (B2); elles comprennent train et validation, hors sauvegarde. Une différence de F1 ou de vitesse ici ne garantit pas le même résultat sur un autre split. Un écart train–validation positif est à lire avec les courbes, pas comme preuve isolée de surapprentissage.

Les historiques permettent de comparer la vitesse de convergence ; les CSV d’erreurs donnent cinq cas par modèle si au moins cinq erreurs existent. Le score softmax affiché est un score du modèle, pas une probabilité calibrée. Examiner les photos dans Colab avant de proposer une explication visuelle.

## Analyse complémentaire — exécution du 22 décembre 2026

B2 atteint 0,9469 de F1 de validation dès la première époque ; A2 commence à 0,1938 et atteint 0,4264 à la huitième. Adam donne les meilleurs résultats des deux familles dans les configurations testées, mais les taux d’apprentissage ne sont pas identiques.

Sur les mêmes 3 927 images de test, A2 reconnaît 68 vaches sur 280, contre 248 pour B2. A2 classe 46 papillons comme des araignées, contre 6 pour B2. La classe Chat est la plus difficile pour A2 (F1 0,0956) ; B2 identifie 242 chats sur 250, contre 13 pour A2. L’examen des images d’erreurs de B2 révèle un cheval étiqueté « vache » : la prédiction « cheval » paraît cohérente avec la photo. Les scores restent ceux du test original ; ces exemples ne suffisent pas pour estimer un taux de mauvais étiquetage.

Les durées des deux essais retenus sont d’environ 22 min 41 s et 20 min 31 s, respectivement ; elles n’incluent pas le préentraînement ImageNet. Les graphiques et tableaux sont ceux de la nouvelle exécution. Le notebook du dépôt conserve le code pour la reproduction.

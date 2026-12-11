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
| A1 | CNN | SGD | 0.0300 | 53794 | 8 | 0.3819 | 1397.1999 |
| A2 | CNN | Adam | 0.0010 | 53794 | 7 | 0.4089 | 1279.6460 |
| B1 | ResNet18 | SGD | 0.0300 | 5130 | 7 | 0.9509 | 1169.2878 |
| B2 | ResNet18 | Adam | 0.0010 | 5130 | 8 | 0.9569 | 1160.7732 |

## Deux modèles retenus · test final

| Essai | Loss | Accuracy | Préc. macro | Rappel macro | F1 macro |
| --- | --- | --- | --- | --- | --- |
| A2 | 1.4760 | 0.4882 | 0.5403 | 0.4147 | 0.4212 |
| B2 | 0.1254 | 0.9605 | 0.9613 | 0.9515 | 0.9561 |

## Analyse

Le transfert converge beaucoup plus tôt dans cette campagne : B2 obtient déjà **0,9469** de F1 macro de validation après une époque et atteint **0,9569** à la huitième. A2 passe de **0,2066** à un pic de **0,4089** à l’époque 7. Entre les époques 7 et 8, sa loss train continue à baisser (1,5377 → 1,5063) tandis que la loss validation remonte (1,4853 → 1,5239) et que le F1 validation recule (0,4089 → 0,3877). C’est un signe local de divergence, pas un diagnostic général : la courbe validation est irrégulière et les scores train sont mesurés sur des lots augmentés. Adam obtient le meilleur checkpoint dans les deux familles, avec +2,69 points de F1 de validation pour le CNN et +0,60 point pour ResNet-18. Les taux initiaux et leur évolution diffèrent, donc ce résultat compare les configurations testées, pas l’optimiseur isolé.

Sur les **3 927 mêmes photos de test**, B2 obtient **0,9561** de F1 macro contre **0,4212** pour A2 (+53,49 points). L’écart test moins validation est de +1,24 point pour A2 et −0,08 point pour B2. La vache est la classe au F1 le plus faible dans les deux cas : **0,0808** pour A2 et **0,9068** pour B2. Pour les **280 images étiquetées « vache »**, le rappel correspond à **12/280** pour A2 et **248/280** pour B2. La matrice montre aussi **134** papillons classés araignée par A2, contre **6** par B2. Les fichiers `results/*_erreurs.csv` documentent cinq erreurs par modèle et ce que prédit l’autre modèle sur ces mêmes images. Le score softmax est un indice de confiance du modèle, pas une probabilité calibrée. La relecture des dix fichiers source est documentée dans `results/observations_visuelles.csv` : une image du dossier « vache » montre un cheval que B2 classe « cheval ». Trois autres exemples de B2 présentent aussi des étiquettes probablement incohérentes ou incertaines. Ces cas, sélectionnés parmi les erreurs, ne permettent pas d’estimer un taux de mauvais étiquetage. Les résultats n’ont pas été recalculés ni les exemples écartés.

Sur cette Tesla T4, A2 a pris **21 min 20 s** et B2 **19 min 21 s** (train et validation, sans les sauvegardes). B2 est donc à la fois plus performant et légèrement plus rapide dans cette exécution ; le coût du préentraînement ImageNet n’est pas compté. Une seule graine et un découpage par fichier limitent la portée de la comparaison. Les améliorations prioritaires seraient de rechercher les quasi-doublons avant le split, répéter avec plusieurs graines, puis tester un dégel partiel de ResNet-18 sur la validation sans réutiliser le test pour les réglages.

Pour repérer les fichiers : `artifacts/split.csv` décrit **18 325** images d’entraînement, **3 927** de validation et **3 927** de test. Les courbes, les matrices de confusion et les métriques figurent dans `results/`. Le notebook du dépôt est sans sorties d’images ; il les régénère à l’exécution.

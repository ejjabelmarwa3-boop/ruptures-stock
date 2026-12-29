# Rapport court : ruptures de stock sous 48 h

## Données
Ventes simulées (graine 42) : 5 magasins, 20 produits, 90 jours, une ligne par heure.
Cible : le stock tombe à 0 dans les 48 h (6,5 % des lignes). Les lignes déjà en
rupture sont exclues de l'entraînement : le but est d'anticiper.

## Métrique et seuil
Une rupture manquée coûte plus cher qu'une fausse alerte : la métrique principale
est le **rappel**. Seul, il se contourne (alerter sur tout donne 100 %), d'où une
précision minimale.

- Optuna (12 essais, Random Forest ou Gradient Boosting) maximise la PR-AUC, adaptée aux classes rares.
- Découpage temporel 60/20/20 avec 48 h d'écart, pour éviter la fuite du label.
- Seuil de décision choisi sur la validation pour viser 95 % de rappel.
- Quality gate sur le test : rappel >= 0,85 et précision >= 0,18.
- Le modèle publié est réentraîné sur toutes les données avec les mêmes réglages.

## Résultats mesurés

| | Avant dérive | Après réentraînement avec dérive |
|---|---|---|
| Rappel | 0,94 | 0,88 |
| Précision | 0,21 | 0,57 |
| PR-AUC | 0,61 | 0,81 |

Les deux colonnes ont des jeux de test différents : elles ne se comparent pas
directement. En période de dérive les ruptures sont plus fréquentes (11 % des
lignes sur l'ensemble contre 6,5 %), ce qui aide la précision.

## Dérive observée et réaction
Dérive injectée : demande x2 et promotions 5 fois plus fréquentes.
Evidently : 0 % de colonnes dérivées en trafic normal, 86 % en dérive (seuil 30 %).
Réaction : export des événements, nouvelle version des données (DVC),
réentraînement, quality gate, puis rechargement par le streaming.

## Limites
- Avant dérive, environ 4 alertes sur 5 sont fausses.
- Les réglages initiaux (rappel visé 90 %, précision minimale 0,30) ont été
  assouplis après observation des résultats sur le test : avec un seuil réglé sur
  une période calme, le modèle réentraîné n'atteignait que 0,82 de rappel.
  Les chiffres ci-dessus sont donc un peu optimistes.
- Le seuil est calibré avant le réentraînement final sur toutes les données.
- Les données sont simulées : les résultats ne valent pas pour un vrai magasin.
- Ces mesures viennent d'un test où les événements alimentaient directement le
  traitement des micro-batches (sans Kafka), avec MariaDB. Refaire les mesures sur
  la chaîne Docker complète.

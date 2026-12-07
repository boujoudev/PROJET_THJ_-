# Calcul d'équilibres de Nash en stratégies mixtes : temps de calcul

Temps d'horloge (s) pour obtenir un profil d'exploitabilité normalisée ≤ ε. LH et SE sont exacts (exploitabilité ~1e-15) ; pour le GA, une exécution par jeu, temps limité (3 s jusqu'à 20 actions, 6 s à 50, 10 s à 100, 15 s à 200) ; une exécution ratée compte pour la limite (censure). SE = énumération des supports (limite 20 s, jeux jusqu'à 15 actions).

## Objectif ε = 1e-2 : taux de succès ; temps médian (s)

| Classe | Taille | Jeux | LH | SE | GA-Classic | GA-ZS |
|---|---|---|---|---|---|---|
| blotto | 10 | 1 | 100% ; 0.0486 | – | 0% ; 10 | 0% ; 10 |
| blotto | 15 | 1 | 100% ; 0.833 | – | 0% ; 15 | 0% ; 15 |
| random-general | 5 | 8 | 100% ; 0.000128 | 100% ; 0.000467 | 100% ; 0.00216 | 100% ; 0.00635 |
| random-general | 10 | 8 | 100% ; 0.000189 | 100% ; 0.00267 | 100% ; 0.00332 | 100% ; 0.0131 |
| random-general | 20 | 8 | 100% ; 0.000395 | – | 88% ; 0.0113 | 88% ; 0.0326 |
| random-general | 50 | 8 | 100% ; 0.00402 | – | 100% ; 0.0419 | 100% ; 0.103 |
| random-general | 100 | 4 | 100% ; 0.0024 | – | 100% ; 0.166 | 100% ; 0.518 |
| random-general | 200 | 3 | 100% ; 10.1 | – | 100% ; 0.342 | 100% ; 0.42 |
| random-zero-sum | 10 | 8 | 100% ; 0.000318 | 100% ; 1.56 | 100% ; 0.0381 | 100% ; 0.0644 |
| random-zero-sum | 50 | 8 | 100% ; 0.00411 | – | 0% ; 6 | 0% ; 6 |
| random-zero-sum | 100 | 4 | 100% ; 0.0217 | – | 0% ; 10 | 0% ; 10 |
| random-zero-sum | 200 | 3 | 100% ; 0.715 | – | 0% ; 15 | 0% ; 15 |
| shapley | 3 | 1 | 100% ; 0.000242 | 100% ; 0.000607 | 100% ; 0.007 | 100% ; 0.0242 |

## Objectif ε = 1e-3 : taux de succès ; temps médian (s)

| Classe | Taille | Jeux | LH | SE | GA-Classic | GA-ZS |
|---|---|---|---|---|---|---|
| blotto | 10 | 1 | 100% ; 0.0486 | – | 0% ; 10 | 0% ; 10 |
| blotto | 15 | 1 | 100% ; 0.833 | – | 0% ; 15 | 0% ; 15 |
| random-general | 5 | 8 | 100% ; 0.000128 | 100% ; 0.000467 | 100% ; 0.00297 | 100% ; 0.00709 |
| random-general | 10 | 8 | 100% ; 0.000189 | 100% ; 0.00267 | 75% ; 0.0215 | 88% ; 0.0324 |
| random-general | 20 | 8 | 100% ; 0.000395 | – | 38% ; 3 | 75% ; 0.187 |
| random-general | 50 | 8 | 100% ; 0.00402 | – | 75% ; 0.102 | 38% ; 6 |
| random-general | 100 | 4 | 100% ; 0.0024 | – | 25% ; 10 | 75% ; 1.59 |
| random-general | 200 | 3 | 100% ; 10.1 | – | 0% ; 15 | 33% ; 15 |
| random-zero-sum | 10 | 8 | 100% ; 0.000318 | 100% ; 1.56 | 25% ; 3 | 62% ; 1.13 |
| random-zero-sum | 50 | 8 | 100% ; 0.00411 | – | 0% ; 6 | 0% ; 6 |
| random-zero-sum | 100 | 4 | 100% ; 0.0217 | – | 0% ; 10 | 0% ; 10 |
| random-zero-sum | 200 | 3 | 100% ; 0.715 | – | 0% ; 15 | 0% ; 15 |
| shapley | 3 | 1 | 100% ; 0.000242 | 100% ; 0.000607 | 100% ; 0.0135 | 100% ; 0.0364 |

## Objectif ε = 1e-6 : taux de succès ; temps médian (s)

| Classe | Taille | Jeux | LH | SE | GA-Classic | GA-ZS |
|---|---|---|---|---|---|---|
| blotto | 10 | 1 | 100% ; 0.0486 | – | 0% ; 10 | 0% ; 10 |
| blotto | 15 | 1 | 100% ; 0.833 | – | 0% ; 15 | 0% ; 15 |
| random-general | 5 | 8 | 100% ; 0.000128 | 100% ; 0.000467 | 100% ; 0.00528 | 100% ; 0.0143 |
| random-general | 10 | 8 | 100% ; 0.000189 | 100% ; 0.00267 | 50% ; 2.01 | 62% ; 0.346 |
| random-general | 20 | 8 | 100% ; 0.000395 | – | 12% ; 3 | 62% ; 0.361 |
| random-general | 50 | 8 | 100% ; 0.00402 | – | 50% ; 3.92 | 25% ; 6 |
| random-general | 100 | 4 | 100% ; 0.0024 | – | 0% ; 10 | 50% ; 7.95 |
| random-general | 200 | 3 | 100% ; 10.1 | – | 0% ; 15 | 0% ; 15 |
| random-zero-sum | 10 | 8 | 100% ; 0.000318 | 100% ; 1.56 | 0% ; 3 | 25% ; 3 |
| random-zero-sum | 50 | 8 | 100% ; 0.00411 | – | 0% ; 6 | 0% ; 6 |
| random-zero-sum | 100 | 4 | 100% ; 0.0217 | – | 0% ; 10 | 0% ; 10 |
| random-zero-sum | 200 | 3 | 100% ; 0.715 | – | 0% ; 15 | 0% ; 15 |
| shapley | 3 | 1 | 100% ; 0.000242 | 100% ; 0.000607 | 100% ; 0.0309 | 100% ; 0.116 |

## Pivots de Lemke-Howson et exploitabilité finale

| Classe | Taille | pivots (médiane) | exploitabilité GA-ZS (médiane) | exploitabilité GA-Classic (médiane) |
|---|---|---|---|---|
| blotto | 10 | 571 | 4.07e-02 | 4.59e-02 |
| blotto | 15 | 3925 | 4.91e-02 | 8.74e-02 |
| random-general | 5 | 4 | 5.56e-07 | 9.10e-07 |
| random-general | 10 | 6 | 9.77e-07 | 5.39e-06 |
| random-general | 20 | 19 | 9.89e-07 | 1.27e-03 |
| random-general | 50 | 164 | 1.21e-03 | 2.60e-05 |
| random-general | 100 | 23 | 1.49e-04 | 2.59e-03 |
| random-general | 200 | 21534 | 1.59e-03 | 1.78e-03 |
| random-zero-sum | 10 | 17 | 6.97e-04 | 2.19e-03 |
| random-zero-sum | 50 | 188 | 4.60e-02 | 4.39e-02 |
| random-zero-sum | 100 | 456 | 6.42e-02 | 8.54e-02 |
| random-zero-sum | 200 | 1374 | 6.25e-02 | 1.22e-01 |
| shapley | 3 | 6 | 9.21e-07 | 6.89e-07 |

Énumération des supports : 0 dépassements du temps limite sur 25 jeux.

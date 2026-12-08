# Un jeu à somme nulle dans une métaheuristique : le duel de populations, puis le calcul d'équilibres de Nash

Projet « Théorie des jeux dans une Métaheuristique » (Dr D. Dahmani).

**Idée.** Un algorithme génétique (GA) à **deux îles** : l'une joue le mélange d'opérateurs *Classic* (80 % croisement
canonique, 20 % mutation), l'autre le mélange *Uniform*. Elles se disputent le budget d'évaluations dans un **jeu à somme
nulle** dont le gain est le progrès du meilleur individu (centré : ce que l'une gagne, l'autre le perd). Hedge avec
*fixed share* met à jour les parts de budget ; le meilleur individu migre vers l'autre île. Ce GA est ensuite utilisé pour
calculer des **équilibres de Nash en stratégies mixtes**, comparé à **Lemke-Howson** et à l'**énumération des supports**
(tous deux implémentés en NumPy).

## Démarrage rapide
```bash
pip install -r requirements.txt
python -m pytest tests -q                 # 107 tests (dont la démo, cliquée en mode headless)
streamlit run app.py                      # démo interactive
python experiments/pilot.py               # pilote : 11 conceptions sur des instances disjointes du test
python experiments/tune_zs.py             # réglage du duel
python experiments/run_benchmark.py       # 6 algorithmes x 10 instances x 30 exécutions (reprenable)
python experiments/analyze.py             # tableaux, Wilcoxon (Holm), Friedman, figures -> results/
python experiments/run_sensitivity.py && python experiments/analyze_sensitivity.py
python experiments/run_nash.py && python experiments/analyze_nash.py     # temps pour le Nash (reprenable)
```
Les scripts écrivent leurs résultats dans `results/` (créé à l'exécution).

## Organisation
| Chemin | Rôle |
|---|---|
| `zsmeta/engine.py` | **algorithme de base** : GA à remplacement parent-enfant, vectorisé (`generation_step`, `run_ga`) |
| `zsmeta/islands.py` | **composante jeu à somme nulle retenue** : le duel de populations (`run_duel`) |
| `zsmeta/zerosum.py` | les trois autres conceptions pilotées : ZS1 (Hedge sur les opérateurs), ZS2 (Hedge sur des profils), ZS3 (jeu matriciel minimax résolu exactement par Lemke-Howson) |
| `zsmeta/selectors.py` | références : Classic, Uniform, Probability Matching, Adaptive Pursuit |
| `zsmeta/problems/` | fonctions continues, TSP (TSPLIB), sac à dos, problème de Nash bimatriciel, avec leurs opérateurs |
| `zsmeta/nash/` | Lemke-Howson, énumération des supports, jeux connus (Shapley, Colonel Blotto, aléatoires), exploitabilité |
| `experiments/` | pilote, réglage, comparaison, sensibilité, Nash, analyses statistiques |
| `tests/` | 107 tests |
| `app.py` | démo Streamlit : laboratoire du duel, course au Nash, jeu contre l'équilibre exact, résultats |
| `data/tsplib/` | instances TSPLIB (eil51, berlin52, st70, kroA100, eil76) et tours optimaux |

## Bibliothèques
- **Noyau (`zsmeta/`) : bibliothèque standard + NumPy uniquement**, comme demandé (y compris Lemke-Howson et le duel).
- **SciPy** (expériences) : tests de Wilcoxon, Friedman, Kruskal-Wallis, Mann-Whitney. **Matplotlib** : figures.
  **pytest** : tests. **Streamlit** : démo seulement.

## Résultats principaux (détail dans le rapport)
- Comparaison sur 10 instances (3 familles) et 1 800 exécutions : le duel a le **meilleur rang moyen (2,30 sur 6)** et le
  **meilleur pire cas (rang 4, contre 6 pour tous les autres)** ; il n'est jamais significativement moins bon que Classic,
  Uniform ou Probability Matching. Friedman global non significatif (p = 0,15) ; coût en temps +30 à 45 % par rapport à Uniform.
- Le jeu apprend la bonne île selon la famille (68 à 82 % du budget à l'île Classic au TSP et au sac à dos, 25 à 42 % en continu).
- Nash : Lemke-Howson est bien plus rapide que le GA presque partout, mais son coût a une queue lourde (21 534 pivots et
  10,1 s sur des jeux 200x200 où le GA donne un équilibre approché, ε = 1e-2, en 0,4 s). Le GA ne résout ni les grands jeux
  à somme nulle ni Colonel Blotto.

## Reproductibilité
Toutes les exécutions sont déterministes. La graine fixe le GA, et la même graine fixe la population initiale de tous les
algorithmes (appariement exploité par le test de Wilcoxon). Le budget est compté en évaluations de la fonction objectif.

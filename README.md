# ratio-gated-kendall

**Concordance de Kendall à seuil de rapport** : un indicateur d'accord des classements entre durées de vie mesurées et prédites,
calculé après exclusion des paires dont les durées mesurées sont trop proches. Il sert à comparer des variantes de conception
(l'ordre est-il le bon quand les durées diffèrent nettement ?), pas à juger l'exactitude ni l'étalonnage d'une prédiction.

*English summary: ratio-gated Kendall concordance (`tau_g`): rank agreement between measured and predicted lives, computed after
a ratio gate removes pairs whose measured lives differ by less than a factor (1+g). At g = 0 it reduces to Kendall's tau
(Goodman-Kruskal gamma if predictions are tied). It measures ordering, not prediction accuracy or calibration. Also provided:
the inverse `g_star` (smallest gate beyond which tau_g stays above a target, with a minimum pair count), the ordering reliability
R(r) computed from the **predicted** ratio, its inverse r\*(P) (what ratio two predictions must have for their order to hold with
probability P; the ratio itself is not predicted, the order is), and percentile bootstrap intervals that resample whole groups
(sources or laboratories). Python 3.10 or later with NumPy and pandas; a standalone NumPy-only file is included
(`simple/ratio_gated_kendall.py`); command line `rgkendall`. Install:
`pip install git+https://github.com/Philippe-AMUZUGA/ratio-gated-kendall.git`. Version 1.1.0, MIT license. The text below is in French.*

## Installation

Python 3.10 ou plus récent, NumPy et pandas (1.5 ou plus récent) sont nécessaires :

```sh
pip install git+https://github.com/Philippe-AMUZUGA/ratio-gated-kendall.git
```

Depuis une copie locale du dépôt :

```sh
pip install .
```

Le fichier voisin `simple/ratio_gated_kendall.py` est une version autonome qui n'utilise que NumPy.
Copier ce fichier avec le fichier `LICENSE` dans votre projet et importer `tau_g`, `g_star`,
`ordering_reliability` et `ratio_for_reliability`. Dans cette version, `tau_g` renvoie un dictionnaire
(et non une classe de données), `ordering_reliability` une liste de dictionnaires et `ratio_for_reliability`
le seul rapport (ou `None`) ; les intervalles par rééchantillonnage n'existent que dans le paquet.

## Définition et interprétation

Fournir les log10 des durées mesurées et prédites, ou les durées strictement positives avec `scale="life"`.
Les deux entrées sont des tableaux finis à une dimension, de même longueur, avec n >= 2.
Chaque paire non ordonnée a un écart mesuré h en log10. Elle est comparable lorsque
`h > 0` et `h >= c - min(1e-12, 1e-6 c)` avec `c = log10(1 + g)`, pour un g fini >= 0.
Parmi les paires comparables :

* C compte les paires dont les signes d'ordre sont non nuls et identiques ;
* D compte les paires dont les signes d'ordre sont opposés ;
* `pred_ties` compte les prédictions égales, qui ne contribuent ni à C ni à D ;
* `n_comparable = C + D + pred_ties` inclut ces égalités de prédiction.

`tau_g = (C - D) / (C + D)` et `concordance = C / (C + D) = (1 + tau_g)/2`.
Les deux valent NaN quand C + D = 0. Les égalités de durées mesurées sont toujours exclues.
Pour g = 0 sans égalités, on retrouve le tau-a et le tau-b de Kendall. Avec des égalités de prédiction,
c'est le gamma de Goodman et Kruskal restreint aux valeurs mesurées distinctes.

L'interprétation visée est : « tau_g = 1 signifie que toute paire observée dont les durées mesurées diffèrent
d'au moins un facteur (1+g) est classée dans le bon ordre par le modèle ». Précisément, cet énoncé vaut pour les
paires dont les prédictions ne sont pas égales : les égalités de prédiction sont exclues du dénominateur. Toujours
examiner `pred_ties` avant de formuler l'énoncé sans restriction. La tolérance en log10 peut aussi admettre des
paires situées infiniment peu en dessous du facteur indiqué.

tau_g n'est pas monotone en général : augmenter g peut retirer des paires concordantes comme des paires discordantes.
Les effectifs et le nombre minimal de paires comptent autant que la valeur de tau.

## Inverse et convention de seuil

L'inverse continu s'écrit, en principe,

```text
inf {g >= 0 : tau(g') >= cible pour tout g' >= g avec C(g')+D(g') >= min_pairs}.
```

Cette expression pose deux difficultés mathématiques aux bornes. Une queue vide satisfait une condition universelle
par vacuité, alors qu'une cible inatteignable doit renvoyer `None`. Par ailleurs, un seuil inclusif garde les paires
situées à la frontière : une borne inférieure n'a pas besoin de satisfaire elle-même la cible. La tolérance en log10
(au plus 1e-12) déplace la frontière de retrait de h vers une valeur légèrement supérieure. Il est donc impossible de
garantir à la fois la borne inférieure continue exacte et un inverse qui passe toujours l'aller-retour.

Cette implémentation suit la **convention des seuils observés** (une cible atteinte seulement au-delà de l'écart observé
le plus grand renvoie `None`, ce qui signifie ici qu'aucune queue admissible n'existe sur la grille observée) :
évaluer zéro et chaque `g = 10**h - 1` pour les écarts mesurés positifs h, puis parcourir ces niveaux en sens inverse.
On renvoie le premier niveau admissible dont tous les niveaux admissibles suivants atteignent la cible. Un niveau est
admissible si `C + D >= min_pairs`, égalités de prédiction exclues. On renvoie `None` s'il n'existe aucune queue
admissible qualifiante. `min_pairs` est un entier strictement positif, la cible est dans [-1, 1]. Le résultat est exact
sur la grille des seuils observés et assure l'aller-retour sur cette grille ; ce n'est pas la borne inférieure continue
en général.

Exemple : avec les mesures `[0, 1, 3]` et les prédictions `[1, 0, 2]`, il y a une paire discordante d'écart 1.
Pour la cible 1, l'inverse sur la grille observée est 99 (écart 2). La borne inférieure continue vaut environ 9,
valeur pour laquelle cette paire discordante est encore incluse à l'égalité exacte. Les deux diffèrent nettement.

## Usage comparatif

tau_g sélectionne les paires d'après leurs durées *mesurées*, ce qui correspond à la façon dont une validation est
rapportée. Quand le modèle sert à choisir entre deux conceptions, seules les *prédictions* sont connues. Deux lectures
des mêmes paires répondent à cette question.

**Lecture directe, fiabilité d'ordre R(r).** Pour un rapport de durées prédites r >= 1, prendre toutes les paires
d'essais dont les prédictions diffèrent d'un facteur au moins égal à r (écart prédit en log10 >= log10 r, avec la même
petite tolérance que ci-dessus). Les paires de durées mesurées égales et les paires de prédictions égales sont exclues.
R(r) est la part des paires restantes dont l'ordre mesuré coïncide avec l'ordre prédit, C/(C+D). Par exemple,
R(2) = 0,94 se lit ainsi : parmi les essais fournis, quand le modèle a prédit une durée au moins double de l'autre,
l'ordre mesuré était le même dans 94 % des paires.

**Lecture inverse, r\*(P).** Les rapports candidats sont 1 et chaque rapport de prédictions observé distinct ; un seuil
de rapport admet toutes les paires situées à ce rapport ou au-delà, de sorte que les paires de rapports prédits égaux
entrent toujours ensemble. Pour une fiabilité cible P, r\* est le plus petit candidat r tel que tout candidat r' >= r
dont R(r') repose sur au moins `min_pairs` paires (50 par défaut) vérifie R(r') >= P ; r est lui-même l'un de ces
candidats, donc R(r\*) >= P. Les réplicats du rééchantillonnage suivent la même règle. C'est la convention des rapports
observés, comme pour g_star. `None` signifie qu'aucun rapport observé ne convient, par exemple P = 1 lorsqu'une paire
discordante subsiste près des plus grands rapports prédits.

Les deux lectures portent sur l'ordre de deux prédictions. L'ordre est estimé avec une fiabilité ; **le rapport n'est
pas prédit** : R(r) ne dit rien de la proximité entre le rapport prédit et le rapport mesuré. R(r) et r\*(P) sont des
estimations tirées d'un jeu d'essais donné, avec leur incertitude d'échantillonnage, et non des propriétés garanties du
modèle hors de ce jeu. Indiquer les effectifs de paires et préférer un rééchantillonnage par groupes entiers (par exemple
des sources ou des laboratoires entiers) lorsque les essais d'un même groupe sont liés.

```python
from rgkendall import ordering_reliability, ratio_for_reliability

table = ordering_reliability(measured, predicted, ratios=[1, 1.5, 2, 3])
print(table)   # ratio, pairs, concordant, discordant, reliability
rstar = ratio_for_reliability(measured, predicted, reliability=0.95, min_pairs=50)
print(rstar.ratio, rstar.pairs, rstar.reliability)   # ratio vaut None si la cible n'est pas atteinte
# intervalles par percentiles en rééchantillonnant des sources entières
table = ordering_reliability(measured, predicted, [2], groups=sources, n_boot=2000, seed=1)
rstar = ratio_for_reliability(measured, predicted, 0.95, groups=sources, n_boot=2000, seed=1)
print(rstar.low, rstar.median, rstar.high, rstar.n_undefined)
```

Avec `n_boot`, `ordering_reliability` ajoute les colonnes `low` et `high`, calculées avec les mêmes tirages pour tous
les rapports, en omettant les réplicats où aucune paire n'entre. `ratio_for_reliability` renvoie un `RStarResult` dont
`low`, `median` et `high` portent sur les réplicats où r\* existe ; `n_undefined` compte les autres. Une valeur élevée
de `n_undefined` indique que la cible n'est pas atteinte de façon fiable.

## Exemples Python

```python
from rgkendall import tau_g, tau_curve, g_star, bootstrap_ci

measured = [5.0, 5.3, 6.0, 6.4]
predicted = [5.1, 5.0, 6.2, 6.3]
result = tau_g(measured, predicted, g=0.1)
print(result.tau, result.concordance, result.C, result.D, result.pred_ties)
curve = tau_curve(measured, predicted)
print(g_star(measured, predicted, tau_target=0.9, min_pairs=2))
print(bootstrap_ci(measured, predicted, g=0.1, n_boot=2000, seed=0))
```

Les colonnes de `tau_curve` sont g, tau, concordance, C, D, pred_ties, n_comparable.
Par défaut, la courbe contient zéro et tous les seuils d'écart observés distincts représentables, triés par ordre
croissant. Des `g_values` explicites conservent l'ordre et les doublons de l'entrée. Les seuils qui dépassent la
capacité des flottants ne sont pas représentables et sont omis.

`bootstrap_ci` renvoie un couple (bas, haut) par percentiles. Avec `groups`, on tire autant de groupes qu'il y en avait
à l'origine, avec remise, en incluant chaque ligne de chaque groupe tiré et toutes les copies répétées. Sinon, on tire
n lignes avec remise. Les réplicats indéfinis sont omis ; si tous le sont, le résultat est (NaN, NaN). Les étiquettes de
groupe manquantes sont refusées. `level` est la probabilité centrale de l'intervalle.

Après installation, lancer l'exemple fourni. `examples/example_welded_joints.csv` est un tableau synthétique de 113 lignes
réparties en 11 séries, produit par `examples/make_synthetic_example.py` (graine fixe) ; il illustre seulement le format
de fichier et les appels, et ne contient aucune mesure publiée :

```sh
python examples/example.py
```

## Ligne de commande

```sh
rgkendall tau examples/example_welded_joints.csv --true log10N_measured --pred log10N_predicted --g 0.1
rgkendall gstar examples/example_welded_joints.csv --true log10N_measured --pred log10N_predicted --tau 1.0 --min-pairs 50
rgkendall curve examples/example_welded_joints.csv --true log10N_measured --pred log10N_predicted --out curve.csv
rgkendall reliability examples/example_welded_joints.csv --true log10N_measured --pred log10N_predicted --ratios 1 1.5 2 3
rgkendall rstar examples/example_welded_joints.csv --true log10N_measured --pred log10N_predicted --reliability 0.95 --min-pairs 50 --groups source --n-boot 2000 --seed 1
```

Toutes les commandes acceptent `--scale life`. `tau`, `gstar` et `rstar` affichent du JSON ; les statistiques indéfinies
et les inverses absents valent `null`. `curve` écrit un CSV ; `reliability` affiche un CSV, ou l'écrit avec `--out`.
`reliability` et `rstar` acceptent `--groups COLONNE --n-boot B --seed S --level L` pour les intervalles par
rééchantillonnage. `python -m rgkendall.cli` fonctionne aussi.

## Calcul et tests

Le calcul à un seul seuil utilise des blocs NumPy vectorisés, visite chaque paire non ordonnée une fois, avec un temps en
O(n**2) et une mémoire de travail en O(n) pour une taille de bloc fixe. La courbe complète par défaut, l'inverse g*,
R(r) et r*(P) conservent les écarts de toutes les paires et les trient : mémoire en O(n**2), temps en O(n**2 log n).
Ils sont prévus pour des jeux de taille modeste ; pour n = 20 000, une courbe complète peut contenir près de
200 millions de lignes. Le coût du rééchantillonnage croît avec le nombre de réplicats. Aucune affirmation de performance
n'est faite sans mesure sur la machine visée.

```sh
pip install -e ".[test]"
python -m pytest --cov=rgkendall --cov-report=term-missing
```

Les tests comprennent 1000 comparaisons aléatoires avec égalités contre une référence scalaire, l'accord avec SciPy,
des vérifications de l'inverse, la conversion d'échelle, les cas limites, le rééchantillonnage par lignes et par groupes,
la parité avec la version autonome et la ligne de commande sur CSV.
R(r) et r*(P) sont comparés à une boucle scalaire indépendante sur 400 cas aléatoires avec égalités, à des cas limites
(durées ou prédictions égales, grille vide, P = 1 non atteint) et à un rééchantillonnage manuel par groupes.
Un dernier test reproduit les valeurs publiées de l'article associé lorsque son tableau supplémentaire est disponible
(chemin dans la variable d'environnement `RGK_SUPPLEMENT`, chemins relatifs lus depuis la racine du dépôt) ; il est
ignoré sinon. SciPy n'est qu'une dépendance de test. Voir `CITATION.cff` pour les métadonnées de citation.

## Licence

MIT. Copyright (c) 2026 Philippe Amuzuga.

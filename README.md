---
title: "4.2 ML Pipeline - GridSearch et RandomizedSearch"
description: "Trouve les meilleurs hyperparamètres d'un modèle avec GridSearchCV et RandomizedSearchCV de scikit-learn."
show_toc: true
---

## Objectifs

- Comprendre la notion de GridSearch
- Savoir utiliser la GridSearch implémentée dans Scikit-Learn
- Savoir utiliser RandomizedSearchCV pour accélérer la recherche

## Pré-requis

Avoir validé la ressource suivante :

[Voir la ressource "4.1 ML Pipeline - Validation croisée"](https://simplonco.github.io/data-4-1-ml-pipeline-validation-croisee/)

## Introduction

Tu sais utiliser des algorithmes de Machine Learning avec Scikit-Learn, et ajuster certains hyperparamètres des modèles. Mais comment choisir les meilleures valeurs pour ces hyperparamètres ? Il n'y a pas de valeur magique, et la solution est donc de tester différentes valeurs, puis de mesurer et comparer une métrique prédéfinie. Afin d'automatiser simplement cette recherche de paramètres, Scikit-Learn intègre GridSearch si tu as une liste de valeurs à essayer, et RandomizedSearch si tu souhaites que Scikit-Learn essaie des valeurs aléatoires.

## Syntaxe

Comme toujours avec scikit-learn, la syntaxe est relativement simple. Ici nous définissons d'abord un dictionnaire `dico` des hyperparamètres à tester. Puis nous initialisons un modèle `grid` qui contient ce dictionnaire ainsi que l'algorithme de machine learning. Enfin, nous entraînons le modèle.  
Dans cet exemple, nous entraînons un KNeighborsClassifier avec 4 valeurs différentes de nombre de voisins :

```python
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

dico = {'n_neighbors' : [1, 10, 50, 100]}
grid = GridSearchCV(KNeighborsClassifier(), dico)
grid.fit(X, y)
```

Nous pouvons ensuite obtenir le meilleur score obtenu, et les paramètres correspondants. Dans notre exemple, le meilleur score est obtenu avec 50 voisins, pour un score de `0.6968`.

```python
print("best score:", grid.best_score_)
print("best parameters:", grid.best_params_)
# best score: 0.6968069574049388
# best parameters: {'n_neighbors': 50}
```

Pour avoir plus de détails, nous pouvons utiliser `cv_results_` :

```python
print(grid.cv_results_)
```

Sortie :

```text
{'mean_fit_time': array([0.00281978, 0.00179338, 0.00193958, 0.00183902]),
 'mean_score_time': array([0.00584178, 0.00633082, 0.00755992, 0.00891247]),
 'mean_test_score': array([0.62127214, 0.67430966, 0.69680696, 0.66859646]),
 'param_n_neighbors': masked_array(data=[1, 10, 50, 100],
              mask=[False, False, False, False],
        fill_value='?',
             dtype=object),
 'params': [{'n_neighbors': 1},
  {'n_neighbors': 10},
  {'n_neighbors': 50},
  {'n_neighbors': 100}],
 'rank_test_score': array([4, 2, 1, 3], dtype=int32),
 'split0_test_score': array([0.57865169, 0.58426966, 0.62359551, 0.57865169]),
 'split1_test_score': array([0.59550562, 0.65168539, 0.70224719, 0.71348315]),
 'split2_test_score': array([0.62146893, 0.68926554, 0.68361582, 0.6779661 ]),
 'split3_test_score': array([0.67231638, 0.70056497, 0.72316384, 0.69491525]),
 'split4_test_score': array([0.63841808, 0.74576271, 0.75141243, 0.6779661 ]),
 'std_fit_time': array([1.93385183e-03, 3.07975533e-05, 7.62360174e-05, 5.20785207e-05]),
 'std_score_time': array([0.00016891, 0.00013661, 0.00010456, 0.00014028]),
 'std_test_score': array([0.0328023 , 0.05410659, 0.04298828, 0.04684685])}
```

Dans ces exemples, `X` et `y` sont les variables explicatives et la variable cible d'un dataset déjà préparé : les scores affichés en commentaire dépendent de ce dataset.

Le résultat semble compliqué, mais il ne l'est pas vraiment. Nous testons 4 paramètres différents de voisins, il y a donc autant de résultats que de paramètres testés. Voici ce qu'ils indiquent :

- **mean\_fit\_time** : le temps en secondes pour l'entraînement du modèle pour chacun des 4 paramètres.
- **mean\_score\_time** : le temps en secondes pour le score pour chacun des 4 paramètres.
- **mean\_test\_score** : le score pour chaque paramètre. Nous retrouvons notre meilleur score `0.6968` en avant-dernière position.
- **params** : les valeurs du paramètre testé.

**Et les `split0_test_score` etc. ?**

Il faut savoir que par défaut, GridSearch applique une **CrossValidation** à 5 découpages (comme `cross_val_score` dans la ressource 4.1). Pour chaque combinaison de paramètres, il entraîne donc 5 modèles, et nous renvoie le score de chaque découpage : ce sont les `split0_test_score`, `split1_test_score`, etc. Le `mean_test_score` est leur moyenne.

C'est pour cela que la fonction s'appelle `GridSearchCV`, les 2 dernières lettres sont pour CrossValidation !

**Et le jeu de test ?**

Pour simplifier, les exemples ci-dessus passent `X` et `y` en entier à `grid.fit`. Mais attention : le meilleur score `best_score_` est le score de la combinaison choisie justement parce qu'elle a le meilleur score. Il est donc un peu optimiste. Dans un vrai projet, garde un jeu de test de côté avec `train_test_split`, lance la GridSearch sur le jeu d'entraînement seulement, puis évalue le meilleur modèle sur le jeu de test :

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state = 42)

grid = GridSearchCV(KNeighborsClassifier(), dico)
grid.fit(X_train, y_train)
print("best score (validation croisée) :", grid.best_score_)
print("score sur le jeu de test :", grid.score(X_test, y_test))
```

Le meilleur score `best_score_` est une moyenne de validation croisée sur le jeu d'entraînement ; évalue ensuite `grid.best_estimator_` sur le jeu de test. Par défaut, GridSearchCV ré-entraîne le meilleur modèle sur tout le jeu d'entraînement : `grid.score(X_test, y_test)` utilise directement ce `best_estimator_`.

**Avec un pipeline**

Si ton modèle a besoin de données standardisées (KNN par exemple), passe à GridSearchCV le pipeline `make_pipeline(StandardScaler(), KNeighborsClassifier())` vu dans la ressource 4.1. Les noms des paramètres prennent alors le nom de l'étape en préfixe, suivi de deux tirets bas : `{'kneighborsclassifier__n_neighbors' : [1, 10, 50, 100]}`. Pour un arbre de décision, qui n'a pas besoin de standardisation, ce n'est pas nécessaire.
{:.alert-info}

**Multi-paramètres**  
Tu peux ajouter d'autres paramètres, et changer le nombre de découpages de la crossvalidation avec `cv`.

```python
from sklearn.model_selection import GridSearchCV

dico = {'n_neighbors' : [1, 10, 50, 100],
        'weights' : ['uniform', 'distance']}
grid = GridSearchCV(KNeighborsClassifier(), dico, cv = 3)
grid.fit(X, y)
```

## Grand nombre de paramètres : RandomizedSearchCV

**Grand nombre de paramètres**

Tu pourrais vouloir tester ton modèle sur un grand nombre de paramètres. Par exemple, testons toutes les valeurs de 2 à 100 voisins :

```python
from sklearn.model_selection import GridSearchCV

dico = {'n_neighbors' : range(2, 101),  # Tous les voisins entre 2 et 100
        'weights' : ['uniform', 'distance']}
grid = GridSearchCV(KNeighborsClassifier(), dico, cv = 3)
grid.fit(X, y)
```

Ça va prendre beaucoup de temps !
{:.alert-warning}

**RandomizedSearchCV**  
Pour accélérer cela, nous utilisons `RandomizedSearchCV`. Comme son nom l'indique, il prend des valeurs aléatoires. Ici il va tester 15 combinaisons de paramètres tirées au hasard :

```python
from sklearn.model_selection import RandomizedSearchCV

dico = {'n_neighbors' : range(2, 101),  # Tous les voisins entre 2 et 100
        'weights' : ['uniform', 'distance']}
rando = RandomizedSearchCV(KNeighborsClassifier(), dico,
                           n_iter = 15)
rando.fit(X, y)
```

Les attributs de sortie seront identiques.  
Les résultats seront très proches, mais avec un temps d'exécution beaucoup plus court.

Sur un GridSearch traditionnel, nous allons tester un certain nombre de valeurs. Pour alléger le traitement, nous allons souvent les répartir de manière équilibrée (graphique de gauche), par exemple en testant les valeurs 10, 20 et 30 pour chacun des deux paramètres.

Un avantage de faire une recherche aléatoire est d'éviter les a priori sur les paramètres. Certains paramètres sont plus importants que d'autres, mais nous n'en savons rien. Utiliser une recherche aléatoire permettrait plus rapidement de découvrir un paramètre intéressant.

![](images/grid-search-vs-random-search.png)

## Ressources

**Documentation officielle RandomizedSearchCV**

[https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html)

**Documentation officielle GridSearchCV**

[https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)

## Challenge

Nous allons nous replonger dans le Titanic. [Le dataset se situe ici.](https://web.stanford.edu/class/archive/cs/cs109/cs109.1166/stuff/titanic.csv) Crée un notebook et, à partir de ce dataset :

Reprends la préparation des données de la ressource 4.1 (encodage de `Sex`, suppression de `Name`).
{:.alert-info}

1. Tu vas effectuer une classification supervisée sur la colonne `Survived`, en utilisant le classifieur decision tree, après un train test split. Tu dois faire apparaître clairement l'**accuracy score du jeu de test**.
2. Avec ce même classifieur, tu vas lancer une **GridSearch** sur le jeu d'entraînement avec les valeurs :
    - tous les entiers de 1 à 50 (inclus) du paramètre `max_depth`
    - tous les entiers de 1 à 15 (inclus) du paramètre `min_samples_leaf`
    - (2, 5, 7, 10, 15, 30) du paramètre `min_samples_split`

Attention, le traitement devrait durer quelques minutes, car GridSearch doit tester 4500 combinaisons de paramètres ! En effet, les combinaisons de paramètres sont 50 * 15 * 6 = 4500.
{:.alert-warning}

{:start="3"}
3. Avec cette recherche via **GridSearch**, quelles sont les meilleures valeurs des hyperparamètres si on cherche à maximiser l'accuracy score ? Quel est l'accuracy score du meilleur modèle sur le jeu de test ?
4. Avec ce même classifieur, tu vas lancer un **RandomizedSearch** sur le jeu d'entraînement, avec les mêmes valeurs des paramètres, en limitant à 200 itérations.

Cette fois, le traitement devrait durer quelques secondes, car nous avons limité à 200 itérations.

{:start="5"}
5. Avec cette recherche via **RandomizedSearch**, quelles sont les meilleures valeurs des hyperparamètres si on cherche à maximiser l'accuracy score ? Quel est l'accuracy score du meilleur modèle sur le jeu de test ?

Les paramètres optimaux peuvent être différents entre les deux méthodes. En effet, en RandomizedSearch, tous les paramètres ne sont pas testés, et plusieurs combinaisons de paramètres peuvent avoir des scores très proches.
{:.alert-info}

**Ici, est-ce bien le cas ?** Les paramètres sont-ils identiques entre grid et random ? Sinon, les scores sont-ils bien très proches ?

### Critères de réussite

- La classification est effectuée avec un decision tree
- La recherche de paramètres via GridSearch est effectuée
- Les meilleurs paramètres sont clairement mis en avant
- La recherche de paramètres via RandomizedSearch est effectuée
- Les meilleurs paramètres sont clairement mis en avant
- Les recherches sont lancées sur le jeu d'entraînement, et les meilleurs modèles sont évalués sur le jeu de test

---

[Voir la solution](solution){:.alert-info}

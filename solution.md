---
title: "4.2 ML Pipeline - GridSearch et RandomizedSearch - Solution"
description: "Trouve les meilleurs hyperparamètres d'un modèle avec GridSearchCV et RandomizedSearchCV de scikit-learn."
show_toc: true
parent: "4.2 ML Pipeline - GridSearch et RandomizedSearch"
---

Voici une solution pour chaque étape du challenge. Ce n'est pas la seule possible : si tu obtiens des résultats proches, ton code est tout aussi valable !

## Classification avec un decision tree

> Effectue une classification supervisée sur la colonne `Survived`, avec le classifieur decision tree, après un train test split. Fais apparaître clairement l'accuracy score du jeu de test.

On reprend la préparation des données de la ressource 4.1 :

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

link = "https://web.stanford.edu/class/archive/cs/cs109/cs109.1166/stuff/titanic.csv"
data = pd.read_csv(link)

# Sex : male => 0, female => 1
data['Sex_nb'] = data['Sex'].map({'male': 0, 'female': 1})

X = data.drop(columns=['Survived', 'Name', 'Sex'])
y = data['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size = 0.8, random_state = 42)

modelDTC = DecisionTreeClassifier(random_state = 0).fit(X_train, y_train)
print("Accuracy score - test set :", modelDTC.score(X_test, y_test))
# Accuracy score - test set : 0.7303370786516854
```

Sans réglage des hyperparamètres, l'arbre pousse jusqu'à apprendre par cœur le jeu d'entraînement : il est en surapprentissage, et son score sur le jeu de test est d'environ 73 %. Le `random_state` du train test split et celui de l'arbre rendent les résultats reproductibles.

## GridSearch

> Avec ce même classifieur, lance une GridSearch sur le jeu d'entraînement avec tous les entiers de 1 à 50 pour `max_depth`, tous les entiers de 1 à 15 pour `min_samples_leaf`, et (2, 5, 7, 10, 15, 30) pour `min_samples_split`. Quelles sont les meilleures valeurs des hyperparamètres si on cherche à maximiser l'accuracy score ? Quel est l'accuracy score du meilleur modèle sur le jeu de test ?

```python
from sklearn.model_selection import GridSearchCV

dico = {'max_depth' : range(1, 51),
        'min_samples_leaf' : range(1, 16),
        'min_samples_split' : [2, 5, 7, 10, 15, 30]}

grid = GridSearchCV(DecisionTreeClassifier(random_state = 0), dico)
grid.fit(X_train, y_train)

print("best score:", grid.best_score_)
print("best parameters:", grid.best_params_)
print("Accuracy score - test set :", grid.score(X_test, y_test))
# best score: 0.8307461792028767
# best parameters: {'max_depth': 7, 'min_samples_leaf': 4, 'min_samples_split': 2}
# Accuracy score - test set : 0.8033707865168539
```

`range(1, 51)` contient les entiers de 1 à 50 : la borne de fin est exclue. GridSearchCV fait une crossvalidation à 5 découpages **sur le jeu d'entraînement** pour chacune des 4500 combinaisons, soit 22 500 entraînements. Le jeu de test, lui, n'a servi à rien pendant la recherche.

`best_score_` (environ 0.83) est la moyenne de validation croisée de la meilleure combinaison sur le jeu d'entraînement. `grid.score(X_test, y_test)` évalue le meilleur modèle (`grid.best_estimator_`, ré-entraîné sur tout le jeu d'entraînement) sur le jeu de test : environ 0.80, contre 0.73 pour l'arbre sans réglage.

## RandomizedSearch

> Avec ce même classifieur, lance un RandomizedSearch sur le jeu d'entraînement, avec les mêmes valeurs des paramètres, en limitant à 200 itérations. Quelles sont les meilleures valeurs des hyperparamètres ? Quel est l'accuracy score du meilleur modèle sur le jeu de test ?

```python
from sklearn.model_selection import RandomizedSearchCV

rando = RandomizedSearchCV(DecisionTreeClassifier(random_state = 0), dico,
                           n_iter = 200)
rando.fit(X_train, y_train)

print("best score:", rando.best_score_)
print("best parameters:", rando.best_params_)
print("Accuracy score - test set :", rando.score(X_test, y_test))
# Par exemple (tes résultats seront différents) :
# best score: 0.8251023873738887
# best parameters: {'min_samples_split': 2, 'min_samples_leaf': 3, 'max_depth': 4}
# Accuracy score - test set : 0.8033707865168539
```

RandomizedSearchCV tire 200 combinaisons au hasard parmi les 4500 : les meilleurs paramètres trouvés changent d'une exécution à l'autre.

## Comparaison

> Les paramètres sont-ils identiques entre grid et random ? Sinon, les scores sont-ils bien très proches ?

```python
print("GridSearch       :", grid.best_score_, grid.best_params_)
print("RandomizedSearch :", rando.best_score_, rando.best_params_)
# GridSearch       : 0.8307461792028767 {'max_depth': 7, 'min_samples_leaf': 4, 'min_samples_split': 2}
# RandomizedSearch : 0.8251023873738887 {'min_samples_split': 2, 'min_samples_leaf': 3, 'max_depth': 4}
# (la ligne RandomizedSearch sera différente chez toi)

# Pour comparer : crossvalidation d'un arbre sans réglage, sur le même jeu d'entraînement
from sklearn.model_selection import cross_val_score
print("Arbre sans réglage :", cross_val_score(DecisionTreeClassifier(random_state = 0), X_train, y_train).mean())
# Arbre sans réglage : 0.7729297772450304
```

Les paramètres sont souvent différents, mais les deux meilleurs scores sont très proches (autour de 0.83), et les scores sur le jeu de test aussi. Plusieurs combinaisons de paramètres donnent presque le même score, et RandomizedSearch trouve l'une d'entre elles en testant 22 fois moins de combinaisons, donc en beaucoup moins de temps.

Pour comparer des scores comparables, on calcule aussi la crossvalidation (5 découpages, comme GridSearchCV, sur le même jeu d'entraînement) d'un arbre sans réglage : environ 0.77. Limiter la croissance de l'arbre (`max_depth`, `min_samples_leaf`, `min_samples_split`) fait gagner environ 6 points : c'est l'effet du réglage des hyperparamètres sur le surapprentissage. Sur le jeu de test, on passe de 0.73 à 0.80.

Le `best_score_` est un peu optimiste : la meilleure combinaison a été choisie justement parce qu'elle avait le meilleur score de validation croisée. C'est pour cela qu'on garde un jeu de test, jamais utilisé pendant la recherche, pour l'évaluation finale.
{:.alert-info}

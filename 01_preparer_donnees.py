"""Prépare les données : séparation train/test, choix de 4 variables, mise à l'échelle.

Les circuits quantiques actuels n'acceptent que peu de qubits : on garde les
N_QUBITS variables les plus informatives (information mutuelle), puis on les
ramène dans [0, pi] pour l'encodage par angles.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from config import (GRAINE, N_QUBITS, FICHIER_SOURCE, COLONNE_CIBLE, DONNEES,
                    N_TRAIN_QUANTIQUE, N_TEST_QUANTIQUE)

df = pd.read_csv(FICHIER_SOURCE)
y = df[COLONNE_CIBLE].values
X = df.drop(columns=[COLONNE_CIBLE])
# Les montants et délais très étalés sont passés en log
colonnes_log = [c for c in X.columns if X[c].min() >= 0 and X[c].max() > 100]
for col in colonnes_log:
    X[col] = np.log1p(X[col])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=GRAINE)

mi = mutual_info_classif(StandardScaler().fit_transform(X_tr), y_tr, random_state=GRAINE)
classement = pd.Series(mi, index=X.columns).sort_values(ascending=False)
gardees = list(classement.index[:N_QUBITS])
print("Importance des variables (information mutuelle) :")
print(classement.round(4).to_string())
print("Variables gardées :", gardees)

echelle = MinMaxScaler(feature_range=(0, np.pi)).fit(X_tr[gardees])
Xq_tr = np.clip(echelle.transform(X_tr[gardees]), 0, np.pi)
Xq_te = np.clip(echelle.transform(X_te[gardees]), 0, np.pi)

# Sous-échantillons équilibrés pour les modèles quantiques (simulation coûteuse)
rng = np.random.default_rng(GRAINE)
def equilibre(Xa, ya, n):
    i1 = rng.choice(np.where(ya == 1)[0], n // 2, replace=False)
    i0 = rng.choice(np.where(ya == 0)[0], n // 2, replace=False)
    idx = rng.permutation(np.concatenate([i0, i1]))
    return Xa[idx], ya[idx]
def stratifie(Xa, ya, n):
    # garde la proportion réelle de fraudes, avec au moins 40 fraudes
    n1 = max(40, int(round(n * ya.mean())))
    i1 = rng.choice(np.where(ya == 1)[0], n1, replace=False)
    i0 = rng.choice(np.where(ya == 0)[0], n - n1, replace=False)
    idx = rng.permutation(np.concatenate([i0, i1]))
    return Xa[idx], ya[idx]

Xs_tr, ys_tr = equilibre(Xq_tr, y_tr, N_TRAIN_QUANTIQUE)
Xs_te, ys_te = stratifie(Xq_te, y_te, N_TEST_QUANTIQUE)

joblib.dump(dict(variables=gardees, echelle=echelle, colonnes_log=colonnes_log, X_tr=Xq_tr, y_tr=y_tr, X_te=Xq_te, y_te=y_te,
                 Xs_tr=Xs_tr, ys_tr=ys_tr, Xs_te=Xs_te, ys_te=ys_te),
            DONNEES / "donnees_preparees.joblib")
print(f"Train complet : {len(y_tr)} | test complet : {len(y_te)} | "
      f"train quantique : {len(ys_tr)} (équilibré) | test quantique : {len(ys_te)}")

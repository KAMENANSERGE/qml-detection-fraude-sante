"""Modèles classiques de référence, sur les mêmes 4 variables que les modèles quantiques.

Chaque modèle est évalué deux fois :
- sur le test complet (réaliste, environ 5 % de fraudes) ;
- sur le petit test utilisé par les modèles quantiques, pour une comparaison équitable.
Les modèles supervisés sont aussi entraînés sur le petit train équilibré (même budget de données).
"""
import joblib
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.svm import SVC
from config import DONNEES, GRAINE
from metriques import evaluer

d = joblib.load(DONNEES / "donnees_preparees.joblib")

# 1. Isolation Forest (non supervisé)
iso = IsolationForest(n_estimators=300, contamination=0.05, random_state=GRAINE).fit(d["X_tr"])
for X, y, jeu in [(d["X_te"], d["y_te"], "complet"), (d["Xs_te"], d["ys_te"], "petit")]:
    score = -iso.score_samples(X)
    evaluer(f"IsolationForest {jeu}", y, (iso.predict(X) == -1).astype(int), score, jeu)

# 2. SVM RBF et Gradient Boosting, entraînés sur le même petit train équilibré que le quantique
for nom, modele in [("SVM RBF", SVC(kernel="rbf", random_state=GRAINE)),
                    ("GradientBoosting", GradientBoostingClassifier(random_state=GRAINE))]:
    modele.fit(d["Xs_tr"], d["ys_tr"])
    for X, y, jeu in [(d["X_te"], d["y_te"], "complet"), (d["Xs_te"], d["ys_te"], "petit")]:
        score = modele.decision_function(X) if hasattr(modele, "decision_function") else modele.predict_proba(X)[:, 1]
        evaluer(f"{nom} petit_train {jeu}", y, modele.predict(X), score, jeu)

# 3. Gradient Boosting entraîné sur tout le train : borne haute classique
gb = GradientBoostingClassifier(random_state=GRAINE).fit(d["X_tr"], d["y_tr"])
evaluer("GradientBoosting train_complet complet", d["y_te"], gb.predict(d["X_te"]),
        gb.predict_proba(d["X_te"])[:, 1], "complet")

"""Calcul et sauvegarde des métriques, identiques pour tous les modèles."""
import json
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from config import RESULTATS

def evaluer(nom, y_vrai, y_pred, score, jeu):
    m = dict(modele=nom, jeu_de_test=jeu,
             rappel=recall_score(y_vrai, y_pred, zero_division=0),
             precision=precision_score(y_vrai, y_pred, zero_division=0),
             f1=f1_score(y_vrai, y_pred, zero_division=0),
             auc_roc=roc_auc_score(y_vrai, score),
             auc_pr=average_precision_score(y_vrai, score))
    m = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
    print(f"{nom:<38} rappel={m['rappel']:.3f} précision={m['precision']:.3f} "
          f"F1={m['f1']:.3f} AUC-ROC={m['auc_roc']:.3f} AUC-PR={m['auc_pr']:.3f}")
    with open(RESULTATS / f"{nom.replace(' ', '_').lower()}.json", "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
    return m

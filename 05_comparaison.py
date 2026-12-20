"""Rassemble les résultats dans un tableau et un graphique de comparaison."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from config import RESULTATS

lignes = [json.load(open(f, encoding="utf-8")) for f in sorted(RESULTATS.glob("*.json"))]
df = pd.DataFrame(lignes)
df.to_csv(RESULTATS / "comparaison.csv", index=False)
petit = df[df.jeu_de_test == "petit"].sort_values("auc_pr", ascending=False)
print("Comparaison sur le même petit jeu de test :")
print(petit[["modele", "rappel", "precision", "f1", "auc_roc", "auc_pr"]].to_string(index=False))

ax = petit.set_index("modele")[["rappel", "f1", "auc_roc", "auc_pr"]].plot.barh(figsize=(9, 5))
ax.set_xlim(0, 1)
ax.set_title("Modèles classiques et quantiques, même jeu de test")
plt.tight_layout()
plt.savefig(RESULTATS / "comparaison.png", dpi=150)
print("Graphique :", RESULTATS / "comparaison.png")

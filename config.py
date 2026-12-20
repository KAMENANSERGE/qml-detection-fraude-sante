"""Paramètres communs du projet QML santé."""
from pathlib import Path

RACINE = Path(__file__).resolve().parent
DONNEES = RACINE / "donnees"
RESULTATS = RACINE / "resultats"
DONNEES.mkdir(exist_ok=True)
RESULTATS.mkdir(exist_ok=True)

GRAINE = 42
N_DOSSIERS = 20000        # taille du jeu fictif complet
TAUX_FRAUDE = 0.05        # 5 % de dossiers frauduleux
N_QUBITS = 4              # nombre de variables gardées = nombre de qubits
N_TRAIN_QUANTIQUE = 200   # sous-échantillon équilibré pour les modèles quantiques
N_TEST_QUANTIQUE = 400

# Pour utiliser tes propres données : mets ton CSV dans donnees/ et indique son nom
# et la colonne cible ci-dessous, puis lance directement 01_preparer_donnees.py
FICHIER_SOURCE = DONNEES / "dossiers_fictifs.csv"
COLONNE_CIBLE = "fraude"

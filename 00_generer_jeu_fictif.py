"""Génère un jeu fictif de dossiers d'assurance santé avec environ 5 % de fraudes.

Les fraudes suivent des schémas simples et réalistes : montants gonflés,
actes trop nombreux, multiplication des prestataires, soins en dehors des heures.
"""
import numpy as np
import pandas as pd
from config import GRAINE, N_DOSSIERS, TAUX_FRAUDE, FICHIER_SOURCE

rng = np.random.default_rng(GRAINE)
n = N_DOSSIERS
fraude = (rng.random(n) < TAUX_FRAUDE).astype(int)

age = rng.integers(1, 85, n)
montant = rng.lognormal(10.5, 0.6, n)                  # en FCFA
nb_actes = rng.poisson(3, n) + 1
nb_prestataires_30j = rng.poisson(1.2, n) + 1
delai_declaration_j = rng.exponential(12, n)
part_pharmacie = rng.beta(2, 5, n)
soins_hors_horaires = (rng.random(n) < 0.08).astype(int)
anciennete_contrat_mois = rng.integers(1, 120, n)

f = fraude == 1
montant[f] *= rng.uniform(1.1, 2.2, f.sum())
nb_actes[f] += rng.poisson(1.5, f.sum())
nb_prestataires_30j[f] += rng.poisson(0.8, f.sum())
delai_declaration_j[f] *= rng.uniform(0.3, 0.9, f.sum())
part_pharmacie[f] = np.clip(part_pharmacie[f] + rng.uniform(0.0, 0.2, f.sum()), 0, 1)
soins_hors_horaires[f] = (rng.random(f.sum()) < 0.2).astype(int)
jeunes = rng.random(f.sum()) < 0.5
anciennete_contrat_mois[np.where(f)[0][jeunes]] = rng.integers(1, 24, jeunes.sum())

df = pd.DataFrame({
    "age": age,
    "montant_fcfa": montant.round(0),
    "nb_actes": nb_actes,
    "nb_prestataires_30j": nb_prestataires_30j,
    "delai_declaration_j": delai_declaration_j.round(1),
    "part_pharmacie": part_pharmacie.round(3),
    "soins_hors_horaires": soins_hors_horaires,
    "anciennete_contrat_mois": anciennete_contrat_mois,
    "fraude": fraude,
})
df.to_csv(FICHIER_SOURCE, index=False)
print(f"{len(df)} dossiers écrits dans {FICHIER_SOURCE} ; fraudes : {df.fraude.mean():.1%}")

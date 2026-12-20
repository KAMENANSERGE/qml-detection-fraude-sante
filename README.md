# QML pour la détection de fraude en assurance santé

Projet personnel de Serge Alain KAMENAN : comparer des modèles quantiques (VQC, QSVM)
à des modèles classiques sur la détection de dossiers frauduleux, avec 4 variables (4 qubits).

## Installation

    pip install -r requirements.txt

## Lancement (depuis ce dossier)

    python lancer_tout.py

ou script par script :

| Script | Rôle | Durée indicative |
| --- | --- | --- |
| 00_generer_jeu_fictif.py | 20 000 dossiers fictifs, 5 % de fraudes | 1 s |
| 01_preparer_donnees.py | séparation train/test, choix des 4 variables, mise à l'échelle dans [0, pi] | 2 s |
| 02_modeles_classiques.py | Isolation Forest, SVM RBF, Gradient Boosting | 5 s |
| 03_vqc_pennylane.py | classifieur quantique variationnel, 4 qubits, 3 couches | 2 à 3 min |
| 04_qsvm_noyau_quantique.py | SVM à noyau quantique (carte de type ZZ) | 5 s |
| 05_comparaison.py | tableau resultats/comparaison.csv et graphique resultats/comparaison.png | 1 s |

## Interface

    py -m streamlit run app.py

Le navigateur s'ouvre sur l'interface : résultats, données, schémas des circuits quantiques,
et un onglet pour tester un dossier avec les trois modèles.

## Utiliser les données du mémoire

1. Copie ton CSV dans `donnees/`.
2. Dans `config.py`, change `FICHIER_SOURCE` et `COLONNE_CIBLE`.
3. Lance à partir de `01_preparer_donnees.py` (le script 00 ne sert qu'au jeu fictif).

Les colonnes doivent être numériques. Ne publie pas de données réelles sans accord écrit.

## Méthode de comparaison

- Les modèles quantiques sont entraînés sur un petit échantillon équilibré (200 dossiers),
  car la simulation est coûteuse. Les SVM et Gradient Boosting sont aussi entraînés sur ce même
  échantillon, pour comparer à budget de données égal.
- Tous les modèles sont évalués sur le même petit jeu de test (400 dossiers, proportion réelle de fraudes).
- Métrique principale : AUC-PR (adaptée aux classes déséquilibrées), puis rappel et F1.

## Premiers résultats (jeu fictif, une seule graine)

| Modèle | Rappel | F1 | AUC-ROC | AUC-PR |
| --- | --- | --- | --- | --- |
| QSVM noyau quantique | 0,750 | 0,387 | 0,847 | 0,459 |
| SVM RBF | 0,725 | 0,354 | 0,820 | 0,399 |
| Gradient Boosting | 0,725 | 0,341 | 0,775 | 0,325 |
| Isolation Forest | 0,300 | 0,320 | 0,761 | 0,307 |
| VQC 4 qubits | 0,725 | 0,382 | 0,818 | 0,295 |

Ces chiffres viennent d'un seul tirage sur un petit test : les écarts ne sont pas encore
significatifs. Prochaine étape : répéter sur 10 graines et donner moyenne et écart-type.

## Suite prévue

- Semaines 3-4 : plusieurs graines, réglage des couches et de l'encodage.
- Semaines 5-6 : simulation du bruit, essai sur IBM Quantum (Qiskit), comparaison sur données du mémoire.
- Semaines 7-8 : dépôt GitHub propre et note de 4 à 6 pages pour les candidatures.

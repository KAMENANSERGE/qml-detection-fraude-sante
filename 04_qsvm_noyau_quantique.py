"""SVM à noyau quantique (QSVM) : k(x, x') = |<phi(x)|phi(x')>|^2, simulé avec PennyLane.

En simulation, on calcule une fois l'état |phi(x)> de chaque dossier, puis le noyau par produit
scalaire (rapide et exact). Sur une vraie machine, on utiliserait le circuit U(x) U(x')^dagger
et la probabilité de revenir à |0000> (fonction recouvrement, gardée plus bas).
"""
import joblib
import numpy as np
import pennylane as qml
from sklearn.svm import SVC
from config import DONNEES, GRAINE, N_QUBITS
from metriques import evaluer

d = joblib.load(DONNEES / "donnees_preparees.joblib")
dev = qml.device("default.qubit", wires=N_QUBITS)

def encodage(x):
    # carte de type ZZ : rotations puis intrications dépendant des produits de variables
    for i in range(N_QUBITS):
        qml.Hadamard(wires=i)
        qml.RZ(2 * x[i], wires=i)
    for i in range(N_QUBITS - 1):
        qml.CNOT(wires=[i, i + 1])
        qml.RZ(2 * (np.pi - x[i]) * (np.pi - x[i + 1]) / np.pi, wires=i + 1)
        qml.CNOT(wires=[i, i + 1])

@qml.qnode(dev)
def recouvrement(x1, x2):
    encodage(x1)
    qml.adjoint(encodage)(x2)
    return qml.probs(wires=range(N_QUBITS))

@qml.qnode(dev)
def etat(x):
    encodage(x)
    return qml.state()

def noyau(A, B):
    SA = np.array([etat(a) for a in A])
    SB = np.array([etat(b) for b in B])
    return np.abs(SA @ SB.conj().T) ** 2

print("Calcul de la matrice de Gram d'entraînement…")
K_tr = noyau(d["Xs_tr"], d["Xs_tr"])
print("Calcul du noyau de test…")
K_te = noyau(d["Xs_te"], d["Xs_tr"])

svm = SVC(kernel="precomputed", random_state=GRAINE).fit(K_tr, d["ys_tr"])
evaluer("QSVM noyau quantique petit", d["ys_te"], svm.predict(K_te), svm.decision_function(K_te), "petit")

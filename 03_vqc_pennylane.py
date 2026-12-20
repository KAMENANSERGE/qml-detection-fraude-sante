"""Classifieur quantique variationnel (VQC) avec PennyLane, simulé sur 4 qubits.

Encodage : AngleEmbedding (une variable par qubit, rotation RY), répété entre les couches
(data re-uploading) pour augmenter l'expressivité.
Ansatz : StronglyEntanglingLayers (rotations et intrications CNOT).
Sortie : valeur moyenne de Z sur le qubit 0, transformée en probabilité de fraude
par une sigmoïde avec échelle et biais entraînables.
"""
import joblib
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from config import DONNEES, GRAINE, N_QUBITS
from metriques import evaluer

N_COUCHES = 3
EPOQUES = 25
TAILLE_LOT = 20

d = joblib.load(DONNEES / "donnees_preparees.joblib")
X_tr, y_tr = d["Xs_tr"], d["ys_tr"]
dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev)
def circuit(poids, x):
    for couche in range(N_COUCHES):
        qml.AngleEmbedding(x, wires=range(N_QUBITS), rotation="Y")
        qml.StronglyEntanglingLayers(poids[couche:couche + 1], wires=range(N_QUBITS))
    return qml.expval(qml.PauliZ(0))

def proba(params, X):
    poids, echelle, biais = params
    z = pnp.stack([circuit(poids, x) for x in X])
    return 1 / (1 + pnp.exp(-(echelle * z + biais)))

def perte(params, X, y):
    p = pnp.clip(proba(params, X), 1e-6, 1 - 1e-6)
    return -pnp.mean(y * pnp.log(p) + (1 - y) * pnp.log(1 - p))

rng = np.random.default_rng(GRAINE)
forme = qml.StronglyEntanglingLayers.shape(n_layers=N_COUCHES, n_wires=N_QUBITS)
params = [pnp.array(rng.normal(0, 0.3, forme), requires_grad=True),
          pnp.array(2.0, requires_grad=True), pnp.array(0.0, requires_grad=True)]
opt = qml.AdamOptimizer(stepsize=0.05)

for epoque in range(EPOQUES):
    for idx in np.array_split(rng.permutation(len(y_tr)), len(y_tr) // TAILLE_LOT):
        params = opt.step(lambda w, e, b: perte([w, e, b], X_tr[idx], y_tr[idx]), *params)
    if epoque % 5 == 0 or epoque == EPOQUES - 1:
        print(f"époque {epoque:2d}  perte train = {float(perte(params, X_tr, y_tr)):.4f}")

s = np.array(proba(params, d["Xs_te"]), dtype=float)
evaluer("VQC 4 qubits petit", d["ys_te"], (s >= 0.5).astype(int), s, "petit")
joblib.dump([np.array(p) for p in params], DONNEES / "vqc_parametres.joblib")

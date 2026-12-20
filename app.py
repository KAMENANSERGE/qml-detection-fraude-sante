"""Interface Streamlit du projet QML santé.

Lancement : streamlit run app.py   (ou : py -m streamlit run app.py)
"""
import json
import subprocess
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import streamlit as st
from sklearn.svm import SVC

from config import DONNEES, FICHIER_SOURCE, GRAINE, N_QUBITS, RACINE, RESULTATS

st.set_page_config(page_title="QML santé", page_icon="⚛️", layout="wide")
st.title("⚛️ QML pour la détection de fraude en assurance santé")
st.caption("Comparaison de modèles quantiques (VQC, QSVM) et classiques, sur 4 variables (4 qubits). "
           "Projet personnel de Serge Alain KAMENAN.")

PREP = DONNEES / "donnees_preparees.joblib"
SCRIPTS = ["00_generer_jeu_fictif.py", "01_preparer_donnees.py", "02_modeles_classiques.py",
           "03_vqc_pennylane.py", "04_qsvm_noyau_quantique.py", "05_comparaison.py"]

# ---------- barre latérale : relancer les calculs ----------
with st.sidebar:
    st.header("Calculs")
    st.write("Relance toute la chaîne (environ 3 minutes, à cause du VQC).")
    if st.button("▶ Relancer tous les scripts"):
        journal = st.empty()
        texte = ""
        for s in SCRIPTS:
            with st.spinner(f"{s} en cours…"):
                r = subprocess.run([sys.executable, s], cwd=RACINE, capture_output=True, text=True)
            texte += f"===== {s} =====\n{r.stdout}{r.stderr}\n"
            journal.code(texte[-3000:])
            if r.returncode != 0:
                st.error(f"Erreur dans {s}")
                break
        st.cache_data.clear()
        st.cache_resource.clear()
        st.success("Terminé")

if not PREP.exists() or not (RESULTATS / "comparaison.csv").exists():
    st.warning("Les résultats n'existent pas encore : clique sur « Relancer tous les scripts » à gauche.")
    st.stop()

@st.cache_data
def charger_donnees():
    comp = pd.read_csv(RESULTATS / "comparaison.csv")
    comp["modele"] = (comp["modele"].str.replace(r" (petit|complet)$", "", regex=True)
                      .str.replace(" petit_train", "").str.replace(" noyau quantique", ""))
    return pd.read_csv(FICHIER_SOURCE), comp

@st.cache_resource
def charger_modeles():
    d = joblib.load(PREP)
    dev = qml.device("default.qubit", wires=N_QUBITS)

    # Noyau quantique (même carte que 04_qsvm_noyau_quantique.py)
    def encodage(x):
        for i in range(N_QUBITS):
            qml.Hadamard(wires=i)
            qml.RZ(2 * x[i], wires=i)
        for i in range(N_QUBITS - 1):
            qml.CNOT(wires=[i, i + 1])
            qml.RZ(2 * (np.pi - x[i]) * (np.pi - x[i + 1]) / np.pi, wires=i + 1)
            qml.CNOT(wires=[i, i + 1])

    @qml.qnode(dev)
    def etat(x):
        encodage(x)
        return qml.state()

    S_tr = np.array([etat(x) for x in d["Xs_tr"]])
    qsvm = SVC(kernel="precomputed", random_state=GRAINE).fit(np.abs(S_tr @ S_tr.conj().T) ** 2, d["ys_tr"])
    svm = SVC(kernel="rbf", random_state=GRAINE).fit(d["Xs_tr"], d["ys_tr"])

    # VQC (mêmes circuit et paramètres que 03_vqc_pennylane.py)
    params = joblib.load(DONNEES / "vqc_parametres.joblib")
    n_couches = params[0].shape[0]

    @qml.qnode(dev)
    def circuit_vqc(poids, x):
        for c in range(n_couches):
            qml.AngleEmbedding(x, wires=range(N_QUBITS), rotation="Y")
            qml.StronglyEntanglingLayers(poids[c:c + 1], wires=range(N_QUBITS))
        return qml.expval(qml.PauliZ(0))

    def proba_vqc(x):
        z = float(circuit_vqc(params[0], x))
        return 1 / (1 + np.exp(-(float(params[1]) * z + float(params[2]))))

    def score_qsvm(x):
        s = etat(x)
        return float(qsvm.decision_function((np.abs(s.conj() @ S_tr.T) ** 2)[None, :])[0])

    return d, svm, score_qsvm, proba_vqc, circuit_vqc, params, etat

if "colonnes_log" not in joblib.load(PREP) or not (DONNEES / "vqc_parametres.joblib").exists():
    st.warning("Les données préparées datent d'une ancienne version : clique sur « Relancer tous les scripts » à gauche.")
    st.stop()

df, comp = charger_donnees()
d, svm, score_qsvm, proba_vqc, circuit_vqc, params, etat = charger_modeles()
variables = d["variables"]

onglets = st.tabs(["📊 Résultats", "🗂️ Données", "⚛️ Circuits quantiques", "🔍 Tester un dossier"])

# ---------- 1. Résultats ----------
with onglets[0]:
    petit = comp[comp.jeu_de_test == "petit"].sort_values("auc_pr", ascending=False)
    meilleur = petit.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Meilleur modèle (AUC-PR)", meilleur.modele, f"{meilleur.auc_pr:.3f}")
    c2.metric("Dossiers de test", len(d["ys_te"]), f"{d['ys_te'].sum()} fraudes")
    c3.metric("Qubits", N_QUBITS)
    st.subheader("Comparaison sur le même jeu de test")
    st.dataframe(petit[["modele", "rappel", "precision", "f1", "auc_roc", "auc_pr"]]
                 .rename(columns={"modele": "Modèle", "rappel": "Rappel", "precision": "Précision",
                                  "f1": "F1", "auc_roc": "AUC-ROC", "auc_pr": "AUC-PR"}),
                 hide_index=True, use_container_width=True)
    metrique = st.radio("Métrique affichée", ["auc_pr", "auc_roc", "f1", "rappel"], horizontal=True,
                        format_func=lambda m: {"auc_pr": "AUC-PR", "auc_roc": "AUC-ROC", "f1": "F1", "rappel": "Rappel"}[m])
    st.bar_chart(petit.set_index("modele")[metrique])
    st.info("Un seul tirage sur un petit jeu de test : les écarts entre modèles ne sont pas encore significatifs.")

# ---------- 2. Données ----------
with onglets[1]:
    c1, c2, c3 = st.columns(3)
    c1.metric("Dossiers", f"{len(df):,}".replace(",", " "))
    c2.metric("Fraudes", f"{int(df.fraude.sum()):,}".replace(",", " "))
    c3.metric("Taux de fraude", f"{df.fraude.mean():.1%}")
    st.write("**Variables gardées pour les qubits :** " + ", ".join(variables))
    col = st.selectbox("Comparer une variable entre dossiers normaux et fraudes", [c for c in df.columns if c != "fraude"])
    fig, ax = plt.subplots(figsize=(7, 3))
    for v, nom in [(0, "normal"), (1, "fraude")]:
        ax.hist(df.loc[df.fraude == v, col], bins=40, alpha=0.6, density=True, label=nom)
    ax.legend(); ax.set_xlabel(col)
    st.pyplot(fig)
    st.dataframe(df.head(200), use_container_width=True)

# ---------- 3. Circuits ----------
with onglets[2]:
    x0 = d["Xs_te"][0]
    st.subheader("Classifieur variationnel (VQC)")
    st.write("Encodage des 4 variables en angles, répété avant chaque couche intriquante (data re-uploading).")
    fig, _ = qml.draw_mpl(circuit_vqc, decimals=None, style="pennylane")(params[0], x0)
    st.pyplot(fig)
    st.subheader("Noyau quantique (QSVM)")
    st.write("Carte de type ZZ : la similarité entre deux dossiers est le recouvrement de leurs états quantiques.")
    fig, _ = qml.draw_mpl(etat, decimals=None, style="pennylane")(x0)
    st.pyplot(fig)

# ---------- 4. Tester un dossier ----------
with onglets[3]:
    st.write("Choisis les valeurs d'un dossier : les trois modèles donnent leur avis.")
    brut = pd.read_csv(FICHIER_SOURCE)
    valeurs = {}
    cols = st.columns(len(variables))
    for c, v in zip(cols, variables):
        lo, hi, med = float(brut[v].quantile(0.01)), float(brut[v].quantile(0.99)), float(brut[v].median())
        if brut[v].nunique() <= 2:
            valeurs[v] = float(c.selectbox(v, [0, 1]))
        else:
            valeurs[v] = c.slider(v, lo, hi, med)
    x = pd.DataFrame([valeurs])[variables]
    for v in d["colonnes_log"]:
        if v in x:
            x[v] = np.log1p(x[v])
    xq = np.clip(d["echelle"].transform(x), 0, np.pi)[0]
    r1, r2, r3 = st.columns(3)
    s_svm = float(svm.decision_function([xq])[0])
    s_qsvm = score_qsvm(xq)
    p_vqc = proba_vqc(xq)
    r1.metric("SVM classique", "⚠️ suspect" if s_svm > 0 else "✅ normal", f"score {s_svm:+.2f}")
    r2.metric("QSVM (quantique)", "⚠️ suspect" if s_qsvm > 0 else "✅ normal", f"score {s_qsvm:+.2f}")
    r3.metric("VQC (quantique)", "⚠️ suspect" if p_vqc >= 0.5 else "✅ normal", f"probabilité {p_vqc:.0%}")
    st.caption("Score positif ou probabilité ≥ 50 % : le modèle signale le dossier. "
               "Les modèles sont entraînés sur des données fictives.")

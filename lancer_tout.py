"""Lance toute la chaîne dans l'ordre."""
import runpy
for s in ["00_generer_jeu_fictif.py", "01_preparer_donnees.py", "02_modeles_classiques.py",
          "03_vqc_pennylane.py", "04_qsvm_noyau_quantique.py", "05_comparaison.py"]:
    print(f"\n===== {s} =====")
    runpy.run_path(s, run_name="__main__")

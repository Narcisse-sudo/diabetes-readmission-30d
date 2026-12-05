
import argparse

from readmission.training import MODELES, fit_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîne et règle un modèle.")
    parser.add_argument("--modele", choices=list(MODELES), default="logistique", help="modèle à entraîner")
    parser.add_argument("--cout", type=float, default=10, help="c : coût d'un faux négatif (un faux positif coûte 1)")
    parser.add_argument("--rapide", action="store_true", help="grille réduite")
    args = parser.parse_args()

    res = fit_model(args.modele, c=args.cout, rapide=args.rapide)
    print(res["grille_cv"].round(3).to_string(index=False))
    print(res["risques"].round(3).to_string(index=False))

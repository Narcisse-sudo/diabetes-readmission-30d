"""Entraînement et réglage des modèles par validation croisée groupée par patient.

Usage
-----
    uv run python scripts/train.py --modele gradient_boosting
    uv run python scripts/train.py --modele tous --n-jobs 4

Sorties : grille, résultats et modèle entraîné dans results/models/<modele>/.
"""

import argparse

from readmission.training import MODELES, fit_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîne et règle un modèle.")
    parser.add_argument("--modele", choices=[*MODELES, "tous"], default="logistique",
                        help="modèle à entraîner, ou « tous » pour les six")
    parser.add_argument("--cout", type=float, default=10,
                        help="c : coût d'un faux négatif (un faux positif coûte 1)")
    parser.add_argument("--rapide", action="store_true", help="grille réduite")
    parser.add_argument("--n-jobs", type=int, default=1, help="nombre de cœurs utilisés")
    parser.add_argument("--sans-ecart-type", action="store_true",
                        help="garder le réglage de plus petit risque au lieu de la règle d'un écart-type")
    args = parser.parse_args()

    if args.modele == "tous":
        noms = list(MODELES)
    else:
        noms = [args.modele]

    for nom in noms:
        res = fit_model(nom,
                        c=args.cout,
                        rapide=args.rapide,
                        n_jobs=args.n_jobs,
                        un_ecart_type=not args.sans_ecart_type)
        print(res["grille_cv"].round(3).to_string(index=False))
        print(res["risques"].round(3).to_string(index=False))

"""Entraînement et réglage des modèles par validation croisée groupée par patient.

Le réglage retenu est celui de plus petit risque moyen en validation croisée. La forêt
aléatoire et le gradient boosting sont réglés par optimisation bayésienne (Optuna).
Le modèle final est la logistique de plus petit risque parmi celles qui sélectionnent des variables.

Usage
-----
    uv run python scripts/train.py --modele gradient_boosting
    uv run python scripts/train.py --modele tous
    uv run python scripts/train.py --modele final

Pendant le calcul, chaque réglage terminé s'affiche avec l'heure et le meilleur risque obtenu,
et il est sauvegardé dans results/models/<modele>/. Si le calcul s'arrête, relancer la même
commande reprend là où il s'était arrêté. Avec --recommencer, il repart de zéro.

Garder --n-jobs 1 (valeur par défaut) pour la forêt et les k plus proches voisins : plusieurs
validations en parallèle saturent la mémoire.

Sorties : réglages essayés, résultats et modèle entraîné dans results/models/<modele>/.
"""

import argparse

from readmission.training import MODELES, fit_model, fit_modele_final

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîne et règle un modèle.")
    parser.add_argument("--modele", choices=[*MODELES, "tous", "final"], default="logistique",
                        help="modèle à entraîner, « tous » pour les six, « final » pour le modèle retenu")
    parser.add_argument("--cout", type=float, default=10,
                        help="c : coût d'un faux négatif (un faux positif coûte 1)")
    parser.add_argument("--rapide", action="store_true", help="grille réduite, sans optimisation bayésienne")
    parser.add_argument("--n-jobs", type=int, default=1, help="nombre de cœurs utilisés")
    parser.add_argument("--essais", type=int, default=None,
                        help="nombre d'essais de l'optimisation bayésienne (forêt et boosting)")
    parser.add_argument("--recommencer", action="store_true",
                        help="efface l'avancement sauvegardé et repart de zéro")
    args = parser.parse_args()

    if args.modele == "final":
        fit_modele_final(c=args.cout)
        raise SystemExit

    noms = list(MODELES) if args.modele == "tous" else [args.modele]

    for nom in noms:
        res = fit_model(nom, c=args.cout, rapide=args.rapide, n_jobs=args.n_jobs, n_essais=args.essais,
                        recommencer=args.recommencer)
        print(res["grille_cv"].head(10).round(4).to_string(index=False))
        print(res["risques"].round(3).to_string(index=False))

![Réhospitalisation à 30 jours des patients diabétiques](assets/banniere.png)

# Réhospitalisation à 30 jours des patients diabétiques

Quand un patient diabétique sort de l'hôpital, peut-on prévoir s'il y reviendra dans les 30 jours ? Nous avons comparé six modèles sur 99 340 séjours et retenu une régression logistique, qu'un médecin peut lire. Elle retrouve 74 % des réhospitalisés sur des patients qu'elle n'a jamais vus. En contrepartie, elle met en alerte 52 % des séjours.

Projet de l'UE Machine Learning (C. Ambroise), M2 DSAF, par Narcisse DALKO et Safa AGOURAM.

## Résultats

Rater un patient qui revient est plus grave que déclencher une alerte pour rien. Nous avons donc supposé qu'un réhospitalisé raté coûte 10 fois plus cher qu'une fausse alerte (c = 10). Les modèles sont comparés sur le risque, c'est-à-dire le coût moyen par séjour. Le meilleur modèle est celui qui a le risque le plus bas.

Le point de comparaison est une règle simple, que nous appelons règle métier : alerter si le patient a déjà été hospitalisé dans l'année. Les valeurs du tableau viennent d'une validation croisée à 5 plis.

| Modèle | Risque (c = 10) | AUC |
|---|---|---|
| Gradient boosting | 0,725 | 0,682 |
| Forêt aléatoire | 0,733 | 0,680 |
| Régression logistique (ridge, 129 colonnes) | 0,745 | 0,671 |
| Régression logistique retenue (elastic-net, 31 colonnes) | 0,747 | 0,671 |
| Bayes naïf | 0,754 | 0,663 |
| k plus proches voisins | 0,754 | 0,667 |
| Analyse discriminante linéaire | 0,757 | 0,669 |
| Règle métier | 0,851 | |

Le gradient boosting a le plus petit risque, sur chacun des 5 plis quand on le compare à la logistique. Nous avons retenu une logistique, parce qu'un médecin peut lire et vérifier son calcul. Son coût moyen par séjour est plus élevé d'environ 3 %. Parmi les logistiques, nous avons pris la meilleure de celles qui éliminent des variables.

Sur le jeu de test (19 773 séjours de 13 998 patients), la logistique a un risque de 0,733, avec un intervalle de confiance à 95 % de 0,709 à 0,757. La règle métier est à 0,842. Le coût moyen des erreurs baisse donc de 13 %. Le boosting est à 0,724.

Le modèle garde 31 colonnes sur 129. Les deux plus fortes sont le nombre d'hospitalisations de l'année précédente et le mode de sortie. Avec 2 hospitalisations dans l'année, par exemple, la cote de réhospitalisation est multipliée par 1,73.

<p align="center">
  <img src="results/figures/coefficients_lasso.png" alt="Coefficients des 31 colonnes gardées par la régression logistique" width="560">
</p>

## Données

Nous utilisons le jeu [Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) de l'UCI (licence CC BY 4.0). Il contient 101 766 séjours dans 130 hôpitaux américains, de 1999 à 2008. Nous avons retiré les séjours terminés par un décès ou en soins palliatifs, ainsi que 3 séjours dont le sexe est inconnu. Il reste 99 340 séjours.

La cible vient de la colonne `readmitted` : elle vaut 1 si le patient est réhospitalisé moins de 30 jours après sa sortie (`<30`), et 0 s'il revient plus tard (`>30`) ou jamais (`NO`). Elle vaut 1 pour 11,4 % des séjours.

Les données ne sont pas dans le dépôt. Un script les télécharge et vérifie leur empreinte md5 (`502f0cc004e4cf71536ec2e61596e42f` pour `diabetic_data.csv`).

## Méthode

Un même patient peut avoir plusieurs séjours. Nous avons donc découpé les données par patient : aucun patient n'est à la fois en apprentissage et en test, ni dans deux plis de la validation croisée.

Aux variables d'origine, nous avons ajouté l'historique du patient, construit avec ses seuls séjours précédents. Nous avons aussi gardé les codes détaillés des diagnostics et des modes de sortie, encodés par la moyenne de la cible.

Pour chaque modèle, on garde les hyperparamètres qui ont le plus petit risque moyen en validation croisée. La forêt et le gradient boosting sont réglés par optimisation bayésienne avec [Optuna](https://optuna.org), les autres modèles sur une grille. On alerte ensuite dès que la probabilité dépasse $\frac{1}{1+c}$, soit 0,091 pour c = 10.

## Lancer le projet

Le projet utilise Python 3.13 et [uv](https://docs.astral.sh/uv/). Si uv n'est pas installé :

```bash
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Cloner le dépôt, installer l'environnement et préparer les données :

```bash
git clone https://github.com/Narcisse-sudo/diabetes-readmission-30d.git
cd diabetes-readmission-30d
uv sync
uv run python scripts/download_data.py
uv run python scripts/preprocess_data.py
```

Évaluer la logistique et le gradient boosting sur le jeu de test :

```bash
uv run python scripts/evaluate.py
```

## Application

L'application donne le risque de retour à l'hôpital d'un patient à partir des informations de son séjour. Elle indique s'il faut alerter selon le coût choisi, et donne l'odds ratio de chaque groupe d'informations. C'est un projet universitaire, à ne pas utiliser pour soigner de vrais patients.

![Application : formulaire du patient à gauche, risque et décision à droite](assets/application.png)

Pour la lancer, après `uv sync` (les données ne sont pas nécessaires) :

```bash
uv run uvicorn app.main:app
```

Le site est alors sur http://localhost:8000 et la documentation de l'API sur http://localhost:8000/docs. Avec Docker :

```bash
docker build -t rehospitalisation .
docker run --rm -p 8000:8000 rehospitalisation
```

L'API et le calcul sont en Python, avec FastAPI. Le site est en HTML, CSS et JavaScript, sans autre outil à installer.

## Réentraîner les modèles

Les six modèles entraînés sont dans `results/models/`, donc cette étape est facultative. Elle remplace les modèles et les résultats enregistrés.

Pour un seul modèle, par exemple la régression logistique :

```bash
uv run python scripts/train.py --modele logistique --n-jobs 5
```

| Modèle | Nom à donner à `--modele` | Durée |
|---|---|---|
| Régression logistique | `logistique` | 1 h 40 |
| Forêt aléatoire | `random_forest` | 3 h |
| Gradient boosting | `gradient_boosting` | 1 h 40 |
| k plus proches voisins | `knn` | 35 min |
| Bayes naïf | `bayes_naif` | 3 min |
| Analyse discriminante linéaire | `lda` | 1 min |

Ces durées sont approximatives. Elles viennent d'un seul entraînement complet sur un ordinateur portable (AMD Ryzen 7 7730U, 8 cœurs, 16 Go de mémoire). Pour la forêt et les k plus proches voisins, utiliser `--n-jobs 1` : ils occupent déjà tous les cœurs, et plusieurs en parallèle saturent la mémoire.

Le script affiche chaque réglage terminé avec l'heure, sa durée et le meilleur risque obtenu. Il sauvegarde aussi l'avancement : si le calcul s'arrête, la même commande reprend là où il en était. L'option `--recommencer` repart de zéro.

Le modèle final se crée ensuite à partir de la grille de la logistique :

```bash
uv run python scripts/train.py --modele final
```

Les tableaux et les figures de comparaison viennent des notebooks 05, 08 et 09. Après un nouvel entraînement, il faut donc les relancer, puis `scripts/evaluate.py` et le notebook 10.

## Tests et notebooks

Lancer les tests :

```bash
uv run pytest
```

Pour les notebooks, choisir l'interpréteur `.venv` dans VS Code.

## Organisation du dépôt

```
├── app/             application web : API FastAPI et site
├── data/            données brutes et nettoyées (non versionnées)
├── notebooks/       01 nettoyage, 02 exploration, 03 à 08 un modèle par notebook,
│                    09 comparaison, 10 test final
├── results/         modèles entraînés, tableaux et figures
├── scripts/         téléchargement, nettoyage, entraînement, évaluation
├── src/readmission/ code partagé par les scripts et les notebooks
└── tests/           tests des données, du nettoyage, du découpage, des critères
                     et de l'application
```

Pour aller vite, lire les notebooks [05](notebooks/05_logistique.ipynb), [09](notebooks/09_comparaison.ipynb) et [10](notebooks/10_test_final.ipynb).

## Limites

Seule une alerte sur 6 environ est justifiée. Les réhospitalisés que le modèle rate sont presque tous des patients sans hospitalisation l'année précédente (96,5 % en validation croisée). Aucun modèle ne dépasse une AUC de 0,69 en validation croisée. Le résultat dépend aussi du coût choisi. À c = 1, le modèle ne fait pas mieux que de ne jamais alerter. À c = 20, il fait à peine mieux que d'alerter tout le monde.

La base ne donne pas de date. Pour construire l'historique du patient, nous avons supposé que les numéros de séjour suivent l'ordre du temps.

Le jeu de test ne départage pas la logistique et le boosting : leur écart est de 0,009, avec un intervalle de -0,006 à 0,025. Nous gardons la logistique parce qu'elle est plus facile à expliquer.

## Référence et licence

Strack B. et al. (2014), *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*, BioMed Research International, [doi:10.1155/2014/781670](https://doi.org/10.1155/2014/781670).

Le code est sous licence [MIT](LICENSE).

# **Réhospitalisation à 30 jours des patients diabétiques**

Projet de l'UE Machine Learning (C. Ambroise), M2 DSAF, par Narcisse DALKO et Safa AGOURAM.

## Mettre en place le projet en local

Chaque membre a sa propre branche sur GitHub : `feature/<prenom>`
(`narcisse` ou `safa`).

**1. Cloner le dépôt (une seule fois)**

```bash
git clone git@github.com:Narcisse-sudo/diabetes-readmission-30d.git
cd diabetes-readmission-30d
```

**2. Se placer sur sa branche (une seule fois)**

```bash
git fetch origin
git switch --track origin/feature/<prenom>
```

Exemple pour Safa : `git switch --track origin/feature/safa`

**3. Vérifier**

```bash
git branch -vv
# * feature/<prenom>  xxxxxxx [origin/feature/<prenom>] ...
```

L'étoile `*` indique la branche sur laquelle on se trouve. Svp que chacun travaille uniquement sur sa branche, jamais sur `main`.

**4. Installer l'environnement**

Le projet utilise [uv](https://docs.astral.sh/uv/) et Python 3.13. Si uv n'est pas installé :

```bash
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Puis, à la racine du dépôt :

```bash
uv sync
```

Cette commande crée l'environnement `.venv/` et installe exactement les versions de `uv.lock`. Pour vérifier :

```bash
uv run python -c "import sklearn, pandas; print('OK')"
```

Dans VS Code, choisir l'interpréteur `.venv` (aussi pour les notebooks). Pour ajouter un paquet : `uv add <paquet>`, puis commiter `pyproject.toml` et `uv.lock`.

**5. Au quotidien**

```bash
git pull origin main        # récupérer ce qui a été fusionné dans main
uv sync                     # mettre l'environnement à jour si uv.lock a changé
# ... travailler, puis :
git add <fichiers>
git commit -m "message clair"
git push
```

Une fois une partie terminée, ouvrir une Pull Request de `feature/<prenom>` vers `main` sur GitHub.


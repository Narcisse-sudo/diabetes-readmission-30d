"""API et site de l'application.

Usage
-----
    uv run uvicorn app.main:app

Le site est sur http://localhost:8000 et la documentation de l'API sur http://localhost:8000/docs.
"""

from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import Body, FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.libelles import OPTIONS
from app.prediction import evaluer
from app.schemas import SEJOUR_TYPE, Options, Prediction, Resultats, Sejour
from readmission.training import RESULTS_DIR

STATIC = Path(__file__).parent / "static"
TABLES = RESULTS_DIR / "tables"

app = FastAPI(
    title="Réhospitalisation à 30 jours",
    description="Risque de réhospitalisation à 30 jours d'un patient diabétique. "
                "Projet universitaire, à ne pas utiliser pour soigner de vrais patients.",
    version="1.0.0",
)


@app.get("/api/sante")
def sante() -> dict[str, str]:
    """Vérifie que l'application répond."""
    return {"statut": "ok"}


@app.get("/api/options")
def options() -> Options:
    """Choix du formulaire et valeurs du séjour type."""
    # Des paires [code, libellé] : un objet JSON changerait l'ordre des codes numériques
    choix = {nom: list(table.items()) for nom, table in OPTIONS.items()}
    return Options(choix=choix, sejour_type=SEJOUR_TYPE)


@app.post("/api/prediction")
def prediction(sejour: Annotated[Sejour, Body(examples=[SEJOUR_TYPE.model_dump()])]) -> Prediction:
    """Probabilité de réhospitalisation à 30 jours. Aucune donnée n'est enregistrée."""
    return Prediction(**evaluer(sejour))


@app.get("/api/resultats")
def resultats() -> Resultats:
    """Mesures des six modèles et du modèle final en validation croisée, puis sur le test pour la
    logistique retenue et le boosting."""
    modeles = pd.read_csv(TABLES / "mesures_modeles.csv", index_col=0)
    regle = pd.read_csv(TABLES / "risque_par_pli.csv", index_col=0).loc["moyenne", "regle_metier"]
    return Resultats(
        modeles=modeles.rename_axis("modele").reset_index().sort_values("risque_c10").to_dict("records"),
        regle_metier=regle,
        test_selon_c=pd.read_csv(TABLES / "test_risque_selon_c.csv").to_dict("records"),
        intervalles=pd.read_csv(TABLES / "test_intervalles_confiance.csv").to_dict("records"),
        alertes=pd.read_csv(TABLES / "test_alertes.csv").to_dict("records"),
    )


@app.get("/", include_in_schema=False)
def accueil():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/figures", StaticFiles(directory=RESULTS_DIR / "figures"), name="figures")

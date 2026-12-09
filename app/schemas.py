"""Format des données reçues et renvoyées par l'API."""

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.libelles import DOSES, MEDICAMENTS, OPTIONS

CODE_CIM9 = re.compile(r"(V\d{2}|E\d{3}|\d{1,3})(\.\d{1,2})?")


class Sejour(BaseModel):
    """Séjour d'un patient, tel qu'il est saisi dans le formulaire.

    Tous les champs sont obligatoires. Les valeurs possibles des champs de texte sont dans /api/options.
    """

    model_config = ConfigDict(extra="forbid")

    # Patient
    age: str
    sexe: str
    origine: str

    # Séjour
    type_admission: str
    provenance: str
    sortie: str
    specialite: str
    payeur: str
    duree: int = Field(ge=1, le=14)
    n_analyses: int = Field(ge=1, le=132)
    n_actes: int = Field(ge=0, le=6)
    n_medicaments: int = Field(ge=1, le=81)

    # Diagnostics (codes CIM-9, vide si absent)
    diag_1: str
    diag_2: str
    diag_3: str
    n_diagnostics: int = Field(ge=1, le=16)

    # Année précédente
    n_consultations: int = Field(ge=0, le=42)
    n_urgences: int = Field(ge=0, le=76)
    n_hospitalisations: int = Field(ge=0, le=21)

    # Séjours précédents du patient dans la base
    n_sejours_avant: int = Field(ge=0, le=39)
    n_rehosp30_avant: int = Field(ge=0, le=39)
    sejour_prec_rehosp30: bool

    # Examens et traitement
    hba1c: str
    glycemie: str
    medicaments: dict[str, str] = Field(description="Dose de chaque médicament. Un médicament absent n'est pas prescrit.")
    autre_medicament: bool

    @field_validator("age", "sexe", "origine", "type_admission", "provenance", "sortie", "specialite",
                     "payeur", "hba1c", "glycemie")
    @classmethod
    def valeur_connue(cls, valeur, info):
        if valeur not in OPTIONS[info.field_name]:
            raise ValueError(f"Valeur inconnue : {valeur}")
        return valeur

    @field_validator("diag_1", "diag_2", "diag_3")
    @classmethod
    def code_cim9(cls, code):
        code = code.strip().upper()
        if code == "":
            return code
        if not CODE_CIM9.fullmatch(code):
            raise ValueError("Code CIM-9 attendu, par exemple 428, 250.13 ou V57")
        # La base écrit 38 et non 038
        return code if code[0] in "VE" else re.sub(r"^0+(?=\d)", "", code)

    @field_validator("medicaments")
    @classmethod
    def medicaments_connus(cls, medicaments):
        for nom, dose in medicaments.items():
            if nom not in MEDICAMENTS or dose not in DOSES:
                raise ValueError(f"Médicament ou dose inconnus : {nom}, {dose}")
        return medicaments

    @model_validator(mode="after")
    def historique_coherent(self):
        if self.n_rehosp30_avant > self.n_sejours_avant:
            raise ValueError("Il ne peut pas y avoir plus de retours à moins de 30 jours que de séjours précédents")
        if self.sejour_prec_rehosp30 and self.n_rehosp30_avant == 0:
            raise ValueError("Si le dernier séjour a été suivi d'un retour à moins de 30 jours, "
                             "le nombre de ces retours vaut au moins 1")
        return self


# Point de départ du formulaire et de l'explication : la modalité la plus fréquente ou la médiane
# de l'apprentissage
SEJOUR_TYPE = Sejour(
    age="60", sexe="Female", origine="Caucasian",
    type_admission="1", provenance="7", sortie="1", specialite="Missing", payeur="Missing",
    duree=4, n_analyses=44, n_actes=1, n_medicaments=15,
    diag_1="250", diag_2="250", diag_3="250", n_diagnostics=8,
    n_consultations=0, n_urgences=0, n_hospitalisations=0,
    n_sejours_avant=0, n_rehosp30_avant=0, sejour_prec_rehosp30=False,
    hba1c="None", glycemie="None", medicaments={}, autre_medicament=False,
)


class Effet(BaseModel):
    """Effet d'un groupe d'informations par rapport au séjour type."""

    groupe: str
    odds_ratio: float = Field(gt=0, description="Nombre qui multiplie la cote du séjour type. 1 : aucun effet")


class Prediction(BaseModel):
    """Risque de réhospitalisation à 30 jours."""

    probabilite: float = Field(ge=0, le=1)
    probabilite_type: float = Field(ge=0, le=1, description="Risque du séjour type")
    effets: list[Effet] = Field(description="De l'odds ratio le plus éloigné de 1 au plus proche")


class Options(BaseModel):
    """Contenu du formulaire."""

    choix: dict[str, list[tuple[str, str]]] = Field(description="Paires (code, libellé) de chaque champ")
    sejour_type: Sejour


class MesuresModele(BaseModel):
    """Mesures d'un modèle en validation croisée."""

    modele: str
    risque_c10: float
    roc_auc: float
    brier: float
    part_alerte_c10: float


class RisqueSelonCout(BaseModel):
    """Risque sur le test pour un coût c."""

    c: int
    seuil: float
    jamais_alerter: float
    toujours_alerter: float
    regle_metier: float
    logistique: float
    gradient_boosting: float


class Intervalle(BaseModel):
    """Mesure sur le test et son intervalle de confiance à 95 %."""

    mesure: str
    estimation: float
    borne_basse_95: float
    borne_haute_95: float


class Alertes(BaseModel):
    """Alertes sur le test à c = 10."""

    modele: str
    vn: int
    fp: int
    fn: int
    vp: int
    part_alerte: float
    rappel: float
    precision: float


class Resultats(BaseModel):
    """Résultats du projet."""

    modeles: list[MesuresModele]
    regle_metier: float = Field(description="Risque de la règle métier en validation croisée")
    test_selon_c: list[RisqueSelonCout]
    intervalles: list[Intervalle]
    alertes: list[Alertes]

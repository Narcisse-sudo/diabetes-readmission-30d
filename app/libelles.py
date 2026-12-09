"""Choix proposés dans le formulaire, avec leur libellé en français.

Les clés sont les codes de la base UCI (voir data/raw/IDS_mapping.csv pour les trois variables *_id).
"""

AGES = {str(a): f"{a} à {a + 9} ans" for a in range(0, 100, 10)}

SEXES = {"Female": "Femme", "Male": "Homme"}

ORIGINES = {
    "Missing": "Non renseignée",
    "AfricanAmerican": "Afro-américaine",
    "Asian": "Asiatique",
    "Caucasian": "Caucasienne",
    "Hispanic": "Hispanique",
    "Other": "Autre",
}

TYPES_ADMISSION = {
    "1": "Urgence vitale (Emergency)",
    "2": "Urgence relative (Urgent)",
    "3": "Programmée",
    "7": "Centre de traumatologie",
    "6": "Non renseigné",
}

PROVENANCES = {
    "7": "Service des urgences",
    "1": "Adressé par un médecin",
    "2": "Adressé par une clinique",
    "3": "Adressé par son assurance santé (HMO)",
    "4": "Transfert d'un autre hôpital",
    "5": "Transfert d'un établissement de soins infirmiers",
    "6": "Transfert d'un autre établissement de santé",
    "17": "Non renseignée",
}

SORTIES = {
    "1": "Retour à domicile",
    "6": "Domicile avec soins à domicile",
    "8": "Domicile avec perfusion",
    "3": "Établissement de soins infirmiers (SNF)",
    "4": "Établissement de soins intermédiaires (ICF)",
    "22": "Centre de rééducation",
    "2": "Autre hôpital de court séjour",
    "5": "Autre type d'hospitalisation",
    "23": "Hôpital de long séjour",
    "28": "Hôpital psychiatrique",
    "7": "Départ contre avis médical",
    "18": "Non renseigné",
}

SPECIALITES = {
    "Missing": "Non renseignée",
    "InternalMedicine": "Médecine interne",
    "Emergency/Trauma": "Urgences et traumatologie",
    "Family/GeneralPractice": "Médecine générale",
    "Cardiology": "Cardiologie",
    "Surgery-General": "Chirurgie générale",
    "Surgery-Cardiovascular/Thoracic": "Chirurgie cardiovasculaire et thoracique",
    "Surgery-Neuro": "Neurochirurgie",
    "Surgery-Vascular": "Chirurgie vasculaire",
    "Gastroenterology": "Gastroentérologie",
    "Hematology/Oncology": "Hématologie et oncologie",
    "Nephrology": "Néphrologie",
    "Neurology": "Neurologie",
    "ObstetricsandGynecology": "Gynécologie obstétrique",
    "Oncology": "Oncologie",
    "Orthopedics": "Orthopédie",
    "Orthopedics-Reconstructive": "Orthopédie reconstructrice",
    "Pediatrics": "Pédiatrie",
    "PhysicalMedicineandRehabilitation": "Médecine physique et rééducation",
    "Psychiatry": "Psychiatrie",
    "Pulmonology": "Pneumologie",
    "Radiologist": "Radiologie",
    "Urology": "Urologie",
}

# La base ne donne pas la signification de ces codes
PAYEURS = {"Missing": "Non renseigné"} | {
    c: c for c in ["BC", "CH", "CM", "CP", "DM", "HM", "MC", "MD", "MP", "OG", "OT", "PO", "SI", "SP", "UN", "WC"]
}

HBA1C = {"None": "Non mesurée", "Norm": "Normale", ">7": "Supérieure à 7 %", ">8": "Supérieure à 8 %"}

GLYCEMIES = {"None": "Non mesurée", "Norm": "Normale", ">200": "Supérieure à 200 mg/dL",
             ">300": "Supérieure à 300 mg/dL"}

# Médicaments gardés par le pré-traitement, les plus prescrits en premier
MEDICAMENTS = {
    "insulin": "Insuline",
    "metformin": "Metformine",
    "glipizide": "Glipizide",
    "glyburide": "Glyburide",
    "pioglitazone": "Pioglitazone",
    "rosiglitazone": "Rosiglitazone",
    "glimepiride": "Glimépiride",
    "repaglinide": "Répaglinide",
    "glyburide-metformin": "Glyburide et metformine",
    "nateglinide": "Natéglinide",
    "acarbose": "Acarbose",
}

DOSES = {"No": "Non prescrit", "Steady": "Dose stable", "Up": "Dose augmentée", "Down": "Dose diminuée"}

# Codes CIM-9 les plus fréquents de la base, proposés à la saisie. Les autres codes sont acceptés.
DIAGNOSTICS = {
    "250": "Diabète",
    "428": "Insuffisance cardiaque",
    "414": "Cardiopathie ischémique chronique",
    "410": "Infarctus aigu du myocarde",
    "411": "Autre cardiopathie ischémique aiguë",
    "413": "Angine de poitrine",
    "424": "Maladie des valves cardiaques",
    "425": "Cardiomyopathie",
    "427": "Trouble du rythme cardiaque",
    "401": "Hypertension",
    "403": "Maladie rénale hypertensive",
    "434": "Occlusion d'une artère cérébrale",
    "435": "Accident ischémique transitoire",
    "786": "Symptômes respiratoires ou thoraciques",
    "486": "Pneumonie",
    "491": "Bronchite chronique",
    "493": "Asthme",
    "496": "Obstruction chronique des voies respiratoires",
    "518": "Autre maladie du poumon",
    "584": "Insuffisance rénale aiguë",
    "585": "Maladie rénale chronique",
    "599": "Infection ou autre trouble urinaire",
    "276": "Trouble de l'eau et des électrolytes",
    "272": "Trouble des lipides",
    "278": "Surpoids et obésité",
    "285": "Anémie",
    "38": "Septicémie",
    "41": "Infection bactérienne",
    "682": "Cellulite ou abcès de la peau",
    "707": "Ulcère chronique de la peau",
    "562": "Diverticules de l'intestin",
    "574": "Calculs biliaires",
    "577": "Maladie du pancréas",
    "715": "Arthrose",
    "820": "Fracture du col du fémur",
    "996": "Complication d'un implant ou d'une greffe",
    "780": "Symptômes généraux",
    "305": "Abus de substances",
    "V57": "Rééducation",
    "V45": "État après une intervention",
}

OPTIONS = {
    "age": AGES,
    "sexe": SEXES,
    "origine": ORIGINES,
    "type_admission": TYPES_ADMISSION,
    "provenance": PROVENANCES,
    "sortie": SORTIES,
    "specialite": SPECIALITES,
    "payeur": PAYEURS,
    "hba1c": HBA1C,
    "glycemie": GLYCEMIES,
    "medicaments": MEDICAMENTS,
    "doses": DOSES,
    "diagnostics": DIAGNOSTICS,
}

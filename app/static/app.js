// Formulaire, appel de l'API et affichage des résultats.

const TAUX_MOYEN = 0.114;      // part de réhospitalisations à 30 jours dans la base

const NOMS_MODELES = {
  gradient_boosting: "Gradient boosting",
  random_forest: "Forêt aléatoire",
  logistique: "Logistique ridge (129 colonnes)",
  modele_final: "Logistique elastic-net (31 colonnes)",
  knn: "k plus proches voisins",
  bayes_naif: "Bayes naïf",
  lda: "Analyse discriminante linéaire",
};

// Patients fictifs. Les champs absents prennent la valeur du séjour type.
const EXEMPLES = {
  type: {},
  faible: {
    age: "50", sexe: "Male", type_admission: "3", provenance: "1", specialite: "Orthopedics",
    diag_1: "715", diag_2: "401", diag_3: "250", n_diagnostics: 5, duree: 2, n_analyses: 20, n_medicaments: 10,
    medicaments: { metformin: "Steady" },
  },
  moyen: {
    sortie: "6", diag_1: "428", diag_2: "427", diag_3: "250", n_diagnostics: 9, duree: 5, n_medicaments: 18,
    n_hospitalisations: 1, n_sejours_avant: 1, medicaments: { insulin: "Steady" },
  },
  eleve: {
    age: "60", sortie: "22", diag_1: "428", diag_2: "585", diag_3: "250", n_diagnostics: 9, duree: 8,
    n_medicaments: 22, n_urgences: 2, n_hospitalisations: 4, n_sejours_avant: 4, n_rehosp30_avant: 2,
    sejour_prec_rehosp30: true, hba1c: ">8", medicaments: { insulin: "Up" },
  },
};

const $ = (id) => document.getElementById(id);
const formulaire = $("formulaire");
const champs = formulaire.elements;

let libellesDiagnostics = {};
let probabilite = null;
let numeroAppel = 0;

const nombre = (x, decimales) =>
  x.toLocaleString("fr-FR", { minimumFractionDigits: decimales, maximumFractionDigits: decimales });
const pourcent = (x, decimales = 1) => `${nombre(100 * x, decimales)} %`;
const champsNommes = () => [...champs].filter((champ) => champ.name);


// ---------- Formulaire ----------

function remplirListe(liste, choix) {
  liste.replaceChildren(...choix.map(([code, libelle]) => new Option(libelle, code)));
}

function creerFormulaire(choix) {
  for (const liste of formulaire.querySelectorAll("select")) remplirListe(liste, choix[liste.name]);

  for (const [code, libelle] of choix.medicaments) {
    const etiquette = document.createElement("label");
    const liste = document.createElement("select");
    liste.name = `med_${code}`;
    remplirListe(liste, choix.doses);
    etiquette.append(libelle, liste);
    $("medicaments").append(etiquette);
  }

  libellesDiagnostics = Object.fromEntries(choix.diagnostics);
  remplirListe($("codes"), choix.diagnostics);
}

function ecrireFormulaire(sejour) {
  for (const champ of champsNommes()) {
    if (champ.name.startsWith("med_")) champ.value = sejour.medicaments[champ.name.slice(4)] ?? "No";
    else if (champ.type === "checkbox") champ.checked = sejour[champ.name];
    else champ.value = sejour[champ.name];
  }
}

function lireFormulaire() {
  const sejour = { medicaments: {} };
  for (const champ of champsNommes()) {
    if (champ.name.startsWith("med_")) sejour.medicaments[champ.name.slice(4)] = champ.value;
    else if (champ.type === "checkbox") sejour[champ.name] = champ.checked;
    else if (champ.type === "number") sejour[champ.name] = Number(champ.value);
    else sejour[champ.name] = champ.value;
  }
  return sejour;
}

// Sans séjour précédent, les deux champs qui en dépendent sont vidés et bloqués
function accorderHistorique() {
  const { n_sejours_avant: sejours, n_rehosp30_avant: retours, sejour_prec_rehosp30: dernier } = champs;
  retours.max = Number(sejours.value);
  retours.disabled = Number(sejours.value) === 0;
  if (retours.disabled) retours.value = 0;
  dernier.disabled = Number(retours.value) === 0;
  if (dernier.disabled) dernier.checked = false;
}

function afficherDiagnostics() {
  for (const texte of formulaire.querySelectorAll("[data-libelle]")) {
    const saisie = champs[texte.dataset.libelle].value.trim().toUpperCase();
    const code = saisie.split(".")[0].replace(/^0+(?=\d)/, "");
    texte.textContent = code === "" ? "Aucun" : libellesDiagnostics[code] ?? "Autre code";
  }
}


// ---------- Prédiction ----------

async function evaluer() {
  accorderHistorique();
  afficherDiagnostics();

  const appel = ++numeroAppel;
  for (const champ of champsNommes()) champ.classList.toggle("invalide", !champ.validity.valid);
  const invalide = champsNommes().find((champ) => !champ.validity.valid);
  if (invalide) {
    const nom = invalide.closest("label").firstChild.textContent.trim();
    afficherErreur(`${nom} : entrez un nombre entier entre ${invalide.min} et ${invalide.max}.`);
    return;
  }

  try {
    const reponse = await fetch("/api/prediction", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(lireFormulaire()),
    });
    const contenu = await reponse.json();
    if (appel !== numeroAppel) return;      // une modification plus récente est en cours
    if (reponse.status === 422) {
      const { loc, msg } = contenu.detail[0];
      champs[loc.at(-1)]?.classList.add("invalide");
      afficherErreur(msg.replace("Value error, ", ""));
      return;
    }
    if (!reponse.ok) throw new Error(reponse.status);
    probabilite = contenu.probabilite;
    afficherErreur(null);
    afficherEffets(contenu);
    afficherDecision();
  } catch {
    if (appel === numeroAppel) {
      afficherErreur("Le calcul n'a pas pu se faire. Vérifiez que l'application est bien lancée, puis réessayez.");
    }
  }
}

function afficherErreur(message) {
  $("erreur").hidden = message === null;
  $("erreur").textContent = message ?? "";
  $("sortie-modele").classList.toggle("perime", message !== null);
  if (message !== null) $("resume").textContent = "Saisie à corriger";
}

function afficherDecision() {
  if (probabilite === null) return;
  const c = Number($("cout").value);
  const seuil = 1 / (1 + c);
  const alerte = probabilite > seuil;

  $("resultat").classList.toggle("alerte", alerte);
  $("probabilite").textContent = pourcent(probabilite);
  $("comparaison").textContent = `La moyenne de la base est de ${pourcent(TAUX_MOYEN)}.`;
  $("remplissage").style.width = `${100 * probabilite}%`;
  $("repere-seuil").style.left = `${100 * seuil}%`;

  const titre = document.createElement("strong");
  titre.textContent = alerte ? "Alerte" : "Pas d'alerte";
  const position = alerte ? "au-dessus" : "en dessous";
  $("decision").replaceChildren(titre, `Le risque est ${position} du seuil de ${pourcent(seuil)}.`);
  $("cout-valeur").textContent = c;
  $("seuil").innerHTML = "Le seuil d'alerte est "
    + `<math><mfrac><mn>1</mn><mrow><mn>1</mn><mo>+</mo><mn>${c}</mn></mrow></mfrac></math>`
    + ` = ${pourcent(seuil)}. C'est le trait noir sur l'échelle.`;
  if ($("erreur").hidden) {
    $("resume").textContent = `${pourcent(probabilite)}, ${titre.textContent.toLowerCase()}. Voir le détail`;
  }
}

function afficherEffets({ probabilite: p, probabilite_type: pType, effets }) {
  const visibles = effets.filter((e) => Math.abs(Math.log(e.odds_ratio)) >= 0.005);
  $("calcul").hidden = visibles.length === 0;
  if (visibles.length === 0) {
    $("effets").textContent = "Aucune différence avec le séjour type.";
    return;
  }
  // Échelle logarithmique : multiplier ou diviser la cote par 2 donne la même longueur
  const maximum = Math.max(Math.log(1.5), ...visibles.map((e) => Math.abs(Math.log(e.odds_ratio))));
  $("effets").replaceChildren(...visibles.map(({ groupe, odds_ratio }) => {
    const ligne = document.createElement("div");
    ligne.className = "effet";
    ligne.innerHTML = "<div><span></span><b></b></div><div class='barre'><i></i></div>";
    ligne.querySelector("span").textContent = groupe;
    ligne.querySelector("b").textContent = `× ${nombre(odds_ratio, 2)}`;
    const barre = ligne.querySelector("i");
    barre.style.width = `${(50 * Math.abs(Math.log(odds_ratio))) / maximum}%`;
    barre.classList.toggle("baisse", odds_ratio < 1);
    return ligne;
  }));
  const cote = (x) => x / (1 - x);
  const produit = effets.reduce((total, e) => total * e.odds_ratio, 1);
  $("calcul").textContent = `La cote du séjour type est de ${nombre(cote(pType), 3)}. Multipliée par ${nombre(produit, 2)}, `
    + `elle donne ${nombre(cote(p), 3)}, donc un risque de ${pourcent(p)}.`;
}


// ---------- Résultats du projet ----------

// Chaque ligne : { valeurs, classe, gras }, où gras est la valeur à mettre en avant
function remplirTable(table, entetes, lignes) {
  const entete = table.createTHead().insertRow();
  for (const texte of entetes) {
    const cellule = document.createElement("th");
    cellule.scope = "col";
    cellule.textContent = texte;
    entete.append(cellule);
  }
  const corps = table.createTBody();
  for (const { valeurs, classe = "", gras } of lignes) {
    const ligne = corps.insertRow();
    ligne.className = classe;
    valeurs.forEach((valeur, i) => {
      const cellule = ligne.insertCell();
      cellule.textContent = valeur;
      if (i > 0 && valeur === gras) cellule.style.fontWeight = 700;
    });
  }
}

async function afficherResultats() {
  const reponse = await fetch("/api/resultats");
  const { modeles, regle_metier, test_selon_c, intervalles, alertes } = await reponse.json();

  const mesure = (nom) => intervalles.find((m) => m.mesure === nom);
  const risque = mesure("risque logistique (c = 10)");
  const regle = mesure("risque règle métier (c = 10)");
  const auc = mesure("AUC logistique");
  const { vp, fn, fp, rappel, part_alerte } = alertes.find((a) => a.modele === "logistique");
  const intervalle = (m) => `entre ${nombre(m.borne_basse_95, 3)} et ${nombre(m.borne_haute_95, 3)} (95 %)`;
  $("test-risque").textContent = nombre(risque.estimation, 3);
  $("test-risque-detail").textContent = `${intervalle(risque)}, contre ${nombre(regle.estimation, 3)} pour la règle métier`;
  $("test-auc").textContent = nombre(auc.estimation, 3);
  $("test-auc-detail").textContent = intervalle(auc);
  $("test-rappel").textContent = pourcent(rappel, 0);
  $("test-rappel-detail").textContent = `${vp.toLocaleString("fr-FR")} sur ${(vp + fn).toLocaleString("fr-FR")}`;
  $("test-alertes").textContent = pourcent(part_alerte, 0);
  $("test-alertes-detail").textContent = `environ une alerte sur ${nombre((vp + fp) / vp, 0)} est justifiée`;

  const lignesModeles = modeles.map((m) => ({
    valeurs: [NOMS_MODELES[m.modele], nombre(m.risque_c10, 3), nombre(m.roc_auc, 3), nombre(m.brier, 4),
              pourcent(m.part_alerte_c10, 0)],
    classe: m.modele === "modele_final" ? "retenu" : "",
  }));
  lignesModeles.push({ valeurs: ["Règle métier", nombre(regle_metier, 3), "", "", ""] });
  remplirTable($("table-modeles"), ["Modèle", "Risque", "AUC", "Score de Brier", "Séjours en alerte"], lignesModeles);

  const lignesCouts = test_selon_c.map((l) => {
    const risques = [l.logistique, l.gradient_boosting, l.regle_metier, l.jamais_alerter, l.toujours_alerter];
    return { valeurs: [l.c, ...risques.map((r) => nombre(r, 3))], gras: nombre(Math.min(...risques), 3) };
  });
  remplirTable($("table-couts"),
    ["Coût c", "Logistique", "Gradient boosting", "Règle métier", "Ne jamais alerter", "Toujours alerter"], lignesCouts);
}


// ---------- Pages et démarrage ----------

function afficherPage() {
  const page = ["resultats", "methode"].find((nom) => location.hash === `#${nom}`) ?? "patient";
  for (const section of document.querySelectorAll(".page")) section.hidden = section.id !== `page-${page}`;
  for (const lien of document.querySelectorAll("nav a")) {
    if (lien.hash === `#${page}`) lien.setAttribute("aria-current", "page");
    else lien.removeAttribute("aria-current");
  }
  window.scrollTo(0, 0);
}

async function demarrer() {
  afficherPage();
  window.addEventListener("hashchange", afficherPage);
  afficherResultats();

  const { choix, sejour_type } = await (await fetch("/api/options")).json();
  creerFormulaire(choix);
  ecrireFormulaire(sejour_type);
  evaluer();

  let attente;
  formulaire.addEventListener("input", () => {
    clearTimeout(attente);
    attente = setTimeout(evaluer, 250);
  });
  formulaire.addEventListener("submit", (evenement) => evenement.preventDefault());
  $("cout").addEventListener("input", afficherDecision);
  $("resume").addEventListener("click", (evenement) => {
    evenement.preventDefault();
    $("resultat").scrollIntoView();
  });
  for (const bouton of document.querySelectorAll("[data-exemple]")) {
    bouton.addEventListener("click", () => {
      ecrireFormulaire({ ...sejour_type, ...EXEMPLES[bouton.dataset.exemple] });
      evaluer();
    });
  }
}

demarrer();

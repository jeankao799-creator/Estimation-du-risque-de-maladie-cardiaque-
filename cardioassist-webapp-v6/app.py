import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


COULEUR_FOND = "#eef2f7"
COULEUR_ENTETE = "#1b3a57"
COULEUR_ENTETE_TEXTE = "#ffffff"
COULEUR_SECTION = "#ffffff"
COULEUR_BORDURE = "#c9d6e3"
COULEUR_ACCENT = "#2e86c1"
COULEUR_ACCENT_FONCE = "#21618c"
COULEUR_TEXTE = "#1b2631"
COULEUR_TEXTE_DISCRET = "#5d6d7e"
COULEUR_RISQUE_FAIBLE_FOND = "#e9f7ef"
COULEUR_RISQUE_FAIBLE_TEXTE = "#1e8449"
COULEUR_RISQUE_ELEVE_FOND = "#fdedec"
COULEUR_RISQUE_ELEVE_TEXTE = "#c0392b"


def charger_le_fichier_csv(chemin_du_fichier):
    encodages_a_essayer = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]
    for encodage in encodages_a_essayer:
        try:
            return pd.read_csv(chemin_du_fichier, encoding=encodage)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError(
        "utf-8", b"", 0, 1,
        f"Impossible de lire '{chemin_du_fichier}' avec les encodages "
        f"essayés {encodages_a_essayer}."
    )


@st.cache_resource
def entrainer():
    data = charger_le_fichier_csv("data/heart.csv")
    data = data.drop_duplicates()

    X = data.drop("target", axis=1)
    y = data["target"]

    X_entrainement, X_test, y_entrainement, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    normalisateur = StandardScaler()
    X_entrainement_normalise = normalisateur.fit_transform(X_entrainement)
    X_test_normalise = normalisateur.transform(X_test)

    modele_1 = LogisticRegression(max_iter=1000)
    modele_1.fit(X_entrainement_normalise, y_entrainement)

    modele_2 = DecisionTreeClassifier(max_depth=4, random_state=42)
    modele_2.fit(X_entrainement_normalise, y_entrainement)

    modele_3 = RandomForestClassifier(n_estimators=100, random_state=42)
    modele_3.fit(X_entrainement_normalise, y_entrainement)

    modeles = {
        "Régression logistique": modele_1,
        "Arbre de décision": modele_2,
        "Random Forest": modele_3,
    }

    from sklearn.metrics import precision_score, recall_score

    resultats_test = {}
    for nom_du_modele, modele in modeles.items():
        predictions = modele.predict(X_test_normalise)
        resultats_test[nom_du_modele] = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions),
            "recall": recall_score(y_test, predictions),
            "matrice_confusion": confusion_matrix(y_test, predictions),
            "rapport": classification_report(
                y_test, predictions, target_names=["Non malade", "Malade"]
            ),
        }

    return modeles, normalisateur, X.columns, data, resultats_test


modeles, normalisateur, colonnes_X, data, resultats_test = entrainer()


CHAMPS_CLINIQUES = [
    {
        "titre": "Profil du patient",
        "champs": [
            ("age", "Âge (années)", "entry", "55"),
            ("sex", "Sexe", "combobox", [("Homme", 1), ("Femme", 0)]),
        ],
    },
    {
        "titre": "Symptômes & antécédents",
        "champs": [
            ("cp", "Type de douleur thoracique", "combobox", [
                ("Angine typique", 0),
                ("Angine atypique", 1),
                ("Douleur non angineuse", 2),
                ("Asymptomatique", 3),
            ]),
            ("exang", "Angine provoquée par l'effort", "combobox", [("Non", 0), ("Oui", 1)]),
            ("fbs", "Glycémie à jeun > 120 mg/dL", "combobox", [("Non", 0), ("Oui", 1)]),
        ],
    },
    {
        "titre": "Examens cliniques",
        "champs": [
            ("trestbps", "Pression artérielle au repos (mm Hg)", "entry", "130"),
            ("chol", "Cholestérol sérique (mg/dl)", "entry", "246"),
            ("thalach", "Fréquence cardiaque max. atteinte", "entry", "150"),
            ("restecg", "Résultat ECG au repos", "combobox", [
                ("Normal", 0),
                ("Anomalie de l'onde ST-T", 1),
                ("Hypertrophie ventriculaire", 2),
            ]),
            ("oldpeak", "Dépression du segment ST (oldpeak)", "entry", "1.0"),
            ("slope", "Pente du segment ST à l'effort", "combobox", [
                ("Ascendante", 0), ("Plate", 1), ("Descendante", 2),
            ]),
            ("ca", "Nombre de vaisseaux colorés (0 à 4)", "combobox", [
                ("0", 0), ("1", 1), ("2", 2), ("3", 3), ("4", 4),
            ]),
            ("thal", "Thalassémie", "combobox", [
                ("Normal", 1), ("Défaut fixe", 2), ("Défaut réversible", 3),
            ]),
        ],
    },
]


st.set_page_config(page_title="CardioAssist — Espace Médecin", page_icon="🩺", layout="centered")

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {COULEUR_FOND};
    }}
    .bloc-entete {{
        background-color: {COULEUR_ENTETE};
        padding: 22px 26px;
        border-radius: 8px;
        margin-bottom: 22px;
    }}
    .bloc-entete h1 {{
        color: {COULEUR_ENTETE_TEXTE};
        margin: 0;
        font-family: 'Segoe UI', sans-serif;
        font-size: 26px;
        font-weight: 700;
    }}
    .bloc-entete p {{
        color: #d6e4f0;
        margin: 6px 0 0 0;
        font-family: 'Segoe UI', sans-serif;
        font-size: 14px;
    }}
    .bloc-section {{
        background-color: {COULEUR_SECTION};
        border: 1px solid {COULEUR_BORDURE};
        border-radius: 6px;
        padding: 18px 20px;
        margin-bottom: 16px;
    }}
    .titre-section {{
        color: {COULEUR_ACCENT_FONCE};
        font-family: 'Segoe UI', sans-serif;
        font-size: 15px;
        font-weight: 700;
        margin-bottom: 12px;
    }}
    div.stButton > button:first-child {{
        background-color: {COULEUR_ACCENT};
        color: white;
        font-family: 'Segoe UI', sans-serif;
        font-weight: 700;
        border: none;
        border-radius: 4px;
        padding: 10px 18px;
    }}
    div.stButton > button:first-child:hover {{
        background-color: {COULEUR_ACCENT_FONCE};
        color: white;
    }}
    div[data-testid="column"]:nth-of-type(2) div.stButton > button:first-child {{
        background-color: {COULEUR_FOND};
        color: {COULEUR_TEXTE_DISCRET};
        border: 1px solid {COULEUR_BORDURE};
        font-weight: 600;
    }}
    div[data-testid="column"]:nth-of-type(2) div.stButton > button:first-child:hover {{
        background-color: {COULEUR_SECTION};
        color: {COULEUR_TEXTE};
    }}
    .bandeau-eleve {{
        background-color: {COULEUR_RISQUE_ELEVE_FOND};
        color: {COULEUR_RISQUE_ELEVE_TEXTE};
        border-radius: 6px;
        padding: 14px 18px;
        font-family: 'Segoe UI', sans-serif;
        margin-bottom: 14px;
    }}
    .bandeau-faible {{
        background-color: {COULEUR_RISQUE_FAIBLE_FOND};
        color: {COULEUR_RISQUE_FAIBLE_TEXTE};
        border-radius: 6px;
        padding: 14px 18px;
        font-family: 'Segoe UI', sans-serif;
        margin-bottom: 14px;
    }}
    .bandeau-titre {{
        font-size: 15px;
        font-weight: 700;
        margin: 0 0 4px 0;
    }}
    .bandeau-texte {{
        font-size: 13px;
        margin: 0;
    }}
    .texte-discret {{
        color: {COULEUR_TEXTE_DISCRET};
        font-family: 'Segoe UI', sans-serif;
        font-size: 13px;
    }}
    .detail-titre {{
        color: {COULEUR_ACCENT_FONCE};
        font-family: 'Segoe UI', sans-serif;
        font-size: 14px;
        font-weight: 700;
        margin: 4px 0 10px 0;
    }}
    .ligne-modele {{
        display: flex;
        align-items: center;
        gap: 14px;
        padding: 6px 0;
        font-family: 'Segoe UI', sans-serif;
    }}
    .ligne-modele .nom {{
        width: 190px;
        color: {COULEUR_TEXTE};
        font-size: 13px;
    }}
    .ligne-modele .valeur {{
        width: 55px;
        color: {COULEUR_TEXTE};
        font-size: 13px;
    }}
    .badge {{
        display: inline-block;
        color: white;
        font-size: 11px;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 4px;
    }}
    .badge-faible {{
        background-color: {COULEUR_RISQUE_FAIBLE_TEXTE};
    }}
    .badge-eleve {{
        background-color: {COULEUR_RISQUE_ELEVE_TEXTE};
    }}
    </style>

    <div class="bloc-entete">
        <h1>🩺 CardioAssist</h1>
        <p>Aide au diagnostic précoce des maladies cardiaques — Espace Médecin</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("Performance des modèles sur les données de test"):
    for nom_du_modele, resultat in resultats_test.items():
        st.write(f"**{nom_du_modele}** — Exactitude : {resultat['accuracy']:.2%}")
        st.text(resultat["rapport"])

        st.markdown(f'<div class="detail-titre">Matrice de confusion — {nom_du_modele}</div>', unsafe_allow_html=True)
        matrice = resultat["matrice_confusion"]
        df_matrice = pd.DataFrame(
            matrice,
            index=["Réel : Non malade", "Réel : Malade"],
            columns=["Prédit : Non malade", "Prédit : Malade"],
        )
        st.table(df_matrice)

    st.markdown('<div class="detail-titre">Comparaison Précision / Rappel / Exactitude</div>', unsafe_allow_html=True)
    noms_modeles = list(resultats_test.keys())
    largeur_barre = 0.25
    positions = range(len(noms_modeles))

    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.bar(
        [p - largeur_barre for p in positions],
        [resultats_test[n]["precision"] for n in noms_modeles],
        width=largeur_barre, label="Précision", color=COULEUR_ACCENT,
    )
    ax1.bar(
        positions,
        [resultats_test[n]["recall"] for n in noms_modeles],
        width=largeur_barre, label="Rappel", color=COULEUR_RISQUE_ELEVE_TEXTE,
    )
    ax1.bar(
        [p + largeur_barre for p in positions],
        [resultats_test[n]["accuracy"] for n in noms_modeles],
        width=largeur_barre, label="Exactitude", color=COULEUR_RISQUE_FAIBLE_TEXTE,
    )
    ax1.set_xticks(list(positions))
    ax1.set_xticklabels(noms_modeles, rotation=15, ha="right")
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("Score")
    ax1.set_title("Précision, rappel et exactitude par modèle")
    ax1.legend()
    plt.tight_layout()
    st.pyplot(fig1)

    st.markdown('<div class="detail-titre">Corrélation entre les caractéristiques cliniques</div>', unsafe_allow_html=True)
    fig2, ax2 = plt.subplots(figsize=(7, 6))
    matrice_correlation = data.corr()
    im = ax2.imshow(matrice_correlation, cmap="coolwarm", vmin=-1, vmax=1)
    ax2.set_xticks(range(len(matrice_correlation.columns)))
    ax2.set_yticks(range(len(matrice_correlation.columns)))
    ax2.set_xticklabels(matrice_correlation.columns, rotation=90, fontsize=8)
    ax2.set_yticklabels(matrice_correlation.columns, fontsize=8)
    for i in range(len(matrice_correlation.columns)):
        for j in range(len(matrice_correlation.columns)):
            ax2.text(
                j, i, f"{matrice_correlation.iloc[i, j]:.1f}",
                ha="center", va="center", color="black", fontsize=6,
            )
    fig2.colorbar(im, ax=ax2, shrink=0.8)
    ax2.set_title("Matrice de corrélation")
    plt.tight_layout()
    st.pyplot(fig2)

    fig, ax = plt.subplots(figsize=(5, 4))
    data["target"].value_counts().sort_index().plot(
        kind="bar", color=["steelblue", "indianred"], ax=ax
    )
    ax.set_title("Nombre de patients malades (1) vs non malades (0)")
    ax.set_xlabel("Statut (0 = sain, 1 = malade)")
    ax.set_ylabel("Nombre de patients")
    plt.xticks(rotation=0)
    st.pyplot(fig)

st.markdown('<div class="bloc-section">', unsafe_allow_html=True)
st.markdown('<div class="titre-section">Identification</div>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
with col1:
    nom_medecin = st.text_input("Médecin")
with col2:
    nom_patient = st.text_input("Patient")
st.markdown('</div>', unsafe_allow_html=True)

valeurs_patient = {}

for groupe in CHAMPS_CLINIQUES:
    st.markdown('<div class="bloc-section">', unsafe_allow_html=True)
    st.markdown(f'<div class="titre-section">{groupe["titre"]}</div>', unsafe_allow_html=True)
    for nom_colonne, texte_affiche, type_champ, options_ou_defaut in groupe["champs"]:
        if type_champ == "combobox":
            libelles = [texte for texte, valeur in options_ou_defaut]
            choix = st.selectbox(texte_affiche, libelles, key=nom_colonne)
            valeurs_patient[nom_colonne] = float(dict(options_ou_defaut)[choix])
        else:
            saisie = st.text_input(texte_affiche, value=options_ou_defaut, key=nom_colonne)
            valeurs_patient[nom_colonne] = saisie
    st.markdown('</div>', unsafe_allow_html=True)

col_a, col_b = st.columns([1, 1])
lancer = col_a.button("Lancer le diagnostic", type="primary")
reinitialiser = col_b.button("Réinitialiser")

if reinitialiser:
    st.rerun()

if lancer:
    try:
        for nom_colonne in valeurs_patient:
            valeurs_patient[nom_colonne] = float(valeurs_patient[nom_colonne])

        patient_saisi = pd.DataFrame([valeurs_patient])[colonnes_X]
        patient_normalise = normalisateur.transform(patient_saisi)

        resultats_par_modele = []
        for nom_du_modele, modele in modeles.items():
            risque_modele = modele.predict_proba(patient_normalise)[0][1]
            resultats_par_modele.append((nom_du_modele, risque_modele))

        nombre_modeles_risque_eleve = sum(1 for _, r in resultats_par_modele if r >= 0.5)
        risque_moyen = sum(r for _, r in resultats_par_modele) / len(resultats_par_modele)
        verdict_global_eleve = nombre_modeles_risque_eleve >= 2

        st.markdown('<div class="bloc-section">', unsafe_allow_html=True)
        st.markdown('<div class="titre-section">Résultat du diagnostic</div>', unsafe_allow_html=True)

        entete_texte = ""
        if nom_patient.strip():
            entete_texte += f"Patient : {nom_patient.strip()}&nbsp;&nbsp;&nbsp;&nbsp;"
        if nom_medecin.strip():
            entete_texte += f"Médecin : {nom_medecin.strip()}"
        if entete_texte:
            st.markdown(f'<p class="texte-discret">{entete_texte}</p>', unsafe_allow_html=True)

        classe_bandeau = "bandeau-eleve" if verdict_global_eleve else "bandeau-faible"
        texte_verdict = "⚠ Verdict global : Risque ÉLEVÉ" if verdict_global_eleve else "✓ Verdict global : Risque FAIBLE"

        st.markdown(
            f"""
            <div class="{classe_bandeau}">
                <p class="bandeau-titre">{texte_verdict}</p>
                <p class="bandeau-texte">
                    Probabilité moyenne des 3 modèles : {risque_moyen:.1%} —
                    {nombre_modeles_risque_eleve}/3 modèle(s) jugent le risque élevé
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="detail-titre">Détail par modèle :</div>', unsafe_allow_html=True)
        for nom_du_modele, risque_modele in resultats_par_modele:
            if risque_modele >= 0.5:
                classe_badge, texte_badge = "badge-eleve", "Risque élevé"
            else:
                classe_badge, texte_badge = "badge-faible", "Risque faible"
            st.markdown(
                f"""
                <div class="ligne-modele">
                    <span class="nom">{nom_du_modele}</span>
                    <span class="valeur">{risque_modele:.1%}</span>
                    <span class="badge {classe_badge}">{texte_badge}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            '<p class="texte-discret">Rappel : outil d\'aide à la décision, '
            'ne remplace pas le jugement clinique.</p>',
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    except ValueError:
        st.warning("Erreur de saisie : merci de vérifier les champs, certaines valeurs sont manquantes ou invalides.")

st.markdown(
    '<p class="texte-discret" style="text-align:center;margin-top:20px;">'
    "Outil pédagogique d'aide à la décision — ne remplace pas un diagnostic médical.</p>",
    unsafe_allow_html=True,
)

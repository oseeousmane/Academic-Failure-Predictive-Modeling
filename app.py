import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="EduRisk · Détection du Décrochage",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# LANGUAGE
# ─────────────────────────────────────────────
LANGS = {
    "fr": {
        "title": "EduRisk",
        "subtitle": "Détection Précoce du Décrochage Scolaire",
        "tagline": "Identifiez les étudiants à risque avant qu'il ne soit trop tard.",
        "nav_home": "Tableau de Bord",
        "nav_predict": "Analyse",
        "nav_about": "À Propos",
        "section_academic": "📚 Profil Académique",
        "section_life": "🌱 Bien-être & Habitudes",
        "section_digital": "💻 Vie Numérique",
        "btn_analyze": "Analyser ce profil",
        "btn_reset": "Réinitialiser",
        "risk_low": "RISQUE FAIBLE",
        "risk_medium": "RISQUE MODÉRÉ",
        "risk_high": "RISQUE ÉLEVÉ",
        "prob_label": "Probabilité d'échec",
        "rec_title": "Recommandations",
        "factors_title": "Leviers de risque",
        "sim_title": "Simulations « Et si… »",
        "sim_before": "Avant",
        "sim_after": "Après",
        "sim_impact": "Impact",
        "card_ia": "IA Entraînée",
        "card_ia_desc": "Modèle XGBoost optimisé sur 5 450 profils étudiants réels.",
        "card_safe": "Anti-Leakage",
        "card_safe_desc": "Aucune note d'examen utilisée. Prédiction 100 % comportementale.",
        "card_xai": "Explicable",
        "card_xai_desc": "Chaque alerte est accompagnée de recommandations concrètes.",
        "how_title": "Comment ça marche ?",
        "step1": "Saisissez le profil de l'étudiant dans le formulaire.",
        "step2": "L'IA analyse les 30+ indicateurs comportementaux.",
        "step3": "Obtenez un score de risque + recommandations personnalisées.",
        "fill_hint": "← Remplissez le formulaire dans la barre latérale puis cliquez sur « Analyser ».",
        "gpa": "GPA antérieur (0 – 4)",
        "age": "Âge",
        "charge": "Charge de cours",
        "devoirs": "Devoirs / semaine",
        "etude": "Heures d'étude / jour",
        "ecran": "Temps écran / jour (h)",
        "trajet": "Trajet école (min)",
        "genre": "Genre",
        "bourse": "Bourse d'études",
        "partiel": "Emploi à temps partiel",
        "env": "Environnement d'étude",
        "diet": "Qualité alimentaire",
        "tutorat": "Recours au tutorat",
        "extra": "Activités parascolaires",
        "delai": "Respect des délais",
        "collab": "Collaboration camarades",
        "internet_usage": "Usage principal d'Internet",
        "internet_q": "Qualité connexion",
        "social_c": "Contenu réseaux sociaux",
        "edu_p": "Éducation des parents",
        "footer": "EduRisk v2.0 · Projet IA & Big Data 2026 · XGBoost + SHAP",
        "model_missing": "⚠️ Modèle non trouvé. Exécutez d'abord le notebook 03_modelisation.ipynb.",
    },
    "en": {
        "title": "EduRisk",
        "subtitle": "Early Detection of Academic Dropout",
        "tagline": "Identify at-risk students before it's too late.",
        "nav_home": "Dashboard",
        "nav_predict": "Analysis",
        "nav_about": "About",
        "section_academic": "📚 Academic Profile",
        "section_life": "🌱 Well-being & Habits",
        "section_digital": "💻 Digital Life",
        "btn_analyze": "Analyze this profile",
        "btn_reset": "Reset",
        "risk_low": "LOW RISK",
        "risk_medium": "MODERATE RISK",
        "risk_high": "HIGH RISK",
        "prob_label": "Dropout probability",
        "rec_title": "Recommendations",
        "factors_title": "Risk Drivers",
        "sim_title": "\"What if…\" Simulations",
        "sim_before": "Before",
        "sim_after": "After",
        "sim_impact": "Impact",
        "card_ia": "Trained AI",
        "card_ia_desc": "XGBoost model optimised on 5,450 real student profiles.",
        "card_safe": "Leakage-Free",
        "card_safe_desc": "No exam score used. 100% behavioural prediction.",
        "card_xai": "Explainable",
        "card_xai_desc": "Every alert comes with concrete, actionable recommendations.",
        "how_title": "How does it work?",
        "step1": "Enter the student profile in the form.",
        "step2": "The AI analyses 30+ behavioural indicators.",
        "step3": "Get a risk score + personalised recommendations.",
        "fill_hint": "← Fill in the form in the sidebar, then click « Analyse ».",
        "gpa": "Previous GPA (0 – 4)",
        "age": "Age",
        "charge": "Course load",
        "devoirs": "Assignments / week",
        "etude": "Study hours / day",
        "ecran": "Screen time / day (h)",
        "trajet": "Commute (min)",
        "genre": "Gender",
        "bourse": "Scholarship",
        "partiel": "Part-time job",
        "env": "Study environment",
        "diet": "Diet quality",
        "tutorat": "Tutoring",
        "extra": "Extracurricular",
        "delai": "Meeting deadlines",
        "collab": "Peer collaboration",
        "internet_usage": "Main internet use",
        "internet_q": "Internet quality",
        "social_c": "Social media content",
        "edu_p": "Parents' education",
        "footer": "EduRisk v2.0 · AI & Big Data Project 2026 · XGBoost + SHAP",
        "model_missing": "⚠️ Model not found. Please run notebook 03_modelisation.ipynb first.",
    },
}

# ─────────────────────────────────────────────
# CSS PREMIUM LIGHT + PURPLE
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

*, *::before, *::after { box-sizing: border-box; font-family: 'Inter', sans-serif; }

/* ── Root palette ── */
:root {
    --bg:        #F4F5FA;
    --surface:   #FFFFFF;
    --border:    #E8EAF6;
    --primary:   #7C3AED;
    --primary-lt:#EDE9FE;
    --primary-dk:#5B21B6;
    --accent:    #6366F1;
    --green:     #10B981;
    --orange:    #F59E0B;
    --red:       #EF4444;
    --text:      #1E1B4B;
    --muted:     #6B7280;
    --radius:    14px;
    --shadow:    0 2px 16px rgba(124,58,237,.08);
    --shadow-lg: 0 8px 32px rgba(124,58,237,.14);
}

/* ── Global background ── */
.stApp { background: var(--bg); }
.stApp > * { font-family: 'Inter', sans-serif; }
body { background: var(--bg); }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
    padding-top: 0 !important;
}
section[data-testid="stSidebar"] > div { padding-top: 0 !important; }

/* Sidebar top logo strip */
.sidebar-logo {
    background: linear-gradient(135deg, var(--primary), var(--accent));
    padding: 1.5rem 1.2rem 1.2rem;
    margin-bottom: 1.4rem;
}
.sidebar-logo h2 { color:#fff; font-size:1.4rem; font-weight:800; margin:0; letter-spacing:-.5px; }
.sidebar-logo p  { color:rgba(255,255,255,.75); font-size:.78rem; margin:.2rem 0 0; }

/* Sidebar section labels */
.sidebar-section {
    font-size:.7rem; font-weight:700; letter-spacing:.1em;
    text-transform:uppercase; color:var(--muted);
    padding: .5rem 0 .3rem; border-top:1px solid var(--border); margin-top:.8rem;
}

/* Slider & inputs */
.stSlider > div > div { accent-color: var(--primary); }
.stSelectbox > div, .stMultiSelect > div { border-radius: 10px !important; }
div[data-testid="stCheckbox"] label { color: var(--text) !important; font-size:.9rem; }

label { color: var(--text) !important; font-size:.88rem !important; font-weight:500 !important; }

/* ── ANALYZE button ── */
.stButton > button {
    background: linear-gradient(135deg, var(--primary), var(--accent)) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: .75rem 1.5rem !important;
    font-weight: 700 !important;
    font-size: .95rem !important;
    letter-spacing: .02em !important;
    width: 100% !important;
    margin-top: .5rem !important;
    box-shadow: 0 4px 16px rgba(124,58,237,.3) !important;
    transition: all .2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(124,58,237,.4) !important;
}

/* ── Page header ── */
.page-header {
    background: linear-gradient(135deg, var(--primary) 0%, var(--accent) 100%);
    border-radius: var(--radius);
    padding: 2rem 2.5rem;
    margin-bottom: 1.8rem;
    color: #fff;
    position: relative;
    overflow: hidden;
}
.page-header::after {
    content:'';
    position:absolute; top:-60px; right:-60px;
    width:220px; height:220px;
    border-radius:50%;
    background:rgba(255,255,255,.07);
}
.page-header h1 { font-size:1.8rem; font-weight:800; margin:0 0 .3rem; letter-spacing:-.5px; }
.page-header p  { font-size:.95rem; margin:0; opacity:.85; }

/* ── KPI Cards ── */
.kpi-card {
    background: var(--surface);
    border-radius: var(--radius);
    padding: 1.4rem 1.6rem;
    box-shadow: var(--shadow);
    border: 1px solid var(--border);
    transition: box-shadow .2s;
    height: 100%;
}
.kpi-card:hover { box-shadow: var(--shadow-lg); }
.kpi-icon { font-size:1.6rem; margin-bottom:.6rem; }
.kpi-value { font-size:2rem; font-weight:800; color:var(--primary); line-height:1; }
.kpi-label { font-size:.82rem; color:var(--muted); margin-top:.35rem; font-weight:500; }

/* ── Verdict banner ── */
.verdict-banner {
    border-radius: var(--radius);
    padding: 1.5rem 2rem;
    margin-bottom: 1rem;
    border: 2px solid transparent;
}
.verdict-low    { background:#ECFDF5; border-color:var(--green); }
.verdict-medium { background:#FFFBEB; border-color:var(--orange); }
.verdict-high   { background:#FEF2F2; border-color:var(--red); }
.verdict-title  { font-size:1.5rem; font-weight:800; letter-spacing:-.3px; margin:0 0 .25rem; }
.verdict-low    .verdict-title { color:var(--green);  }
.verdict-medium .verdict-title { color:var(--orange); }
.verdict-high   .verdict-title { color:var(--red);    }
.verdict-sub    { font-size:.9rem; color:var(--muted); margin:0; }

/* ── Content cards ── */
.content-card {
    background: var(--surface);
    border-radius: var(--radius);
    padding: 1.6rem 1.8rem;
    box-shadow: var(--shadow);
    border: 1px solid var(--border);
    height: 100%;
    display: flex;
    flex-direction: column;
    transition: box-shadow .2s, transform .2s;
    min-height: 180px;
}
.content-card:hover {
    box-shadow: var(--shadow-lg);
    transform: translateY(-2px);
}
/* ── Feature cards (home 3-column) ── */
.feature-card {
    background: var(--surface);
    border-radius: var(--radius);
    padding: 2rem 1.8rem;
    box-shadow: var(--shadow);
    border: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    min-height: 200px;
    transition: box-shadow .2s, transform .2s;
    height: 100%;
}
.feature-card:hover {
    box-shadow: var(--shadow-lg);
    transform: translateY(-3px);
}
.feature-icon {
    width: 48px; height: 48px;
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.5rem;
    margin-bottom: 1rem;
    flex-shrink: 0;
}
.feature-title {
    font-size: 1rem; font-weight: 700;
    margin-bottom: .4rem; letter-spacing: -.2px;
}
.feature-desc {
    font-size: .85rem; color: #6B7280;
    line-height: 1.6; flex: 1;
}
.card-title {
    font-size:.75rem; font-weight:700; letter-spacing:.1em;
    text-transform:uppercase; color:var(--primary);
    margin-bottom:1rem; padding-bottom:.6rem;
    border-bottom:2px solid var(--primary-lt);
}

/* ── Recommendation items ── */
.rec-item {
    display:flex; gap:.8rem; align-items:flex-start;
    padding:.7rem .8rem; border-radius:10px; margin-bottom:.5rem;
    border-left:3px solid transparent;
    background:var(--bg);
}
.rec-urgent { border-left-color:var(--red);    }
.rec-medium { border-left-color:var(--orange); }
.rec-good   { border-left-color:var(--green);  }
.rec-icon   { font-size:1.1rem; margin-top:.05rem; flex-shrink:0; }
.rec-body strong { display:block; font-size:.88rem; color:var(--text); font-weight:600; }
.rec-body span   { font-size:.8rem; color:var(--muted); }

/* ── Scenario cards ── */
.sim-card {
    background: var(--surface);
    border-radius: var(--radius);
    padding: 1.2rem;
    box-shadow: var(--shadow);
    border: 1px solid var(--border);
    text-align:center;
}
.sim-label  { font-size:.78rem; color:var(--primary); font-weight:700; margin-bottom:.7rem; text-transform:uppercase; letter-spacing:.06em; }
.sim-values { display:flex; justify-content:space-around; align-items:center; margin-bottom:.5rem; }
.sim-val    { font-size:1.4rem; font-weight:800; color:var(--text); }
.sim-arrow  { font-size:1.6rem; font-weight:900; }
.sim-delta  { font-size:.85rem; font-weight:700; margin-top:.3rem; }
.delta-neg  { color:var(--green);  }
.delta-pos  { color:var(--red);    }

/* ── Feature pills ── */
.pill {
    display:inline-block; padding:.2rem .7rem; border-radius:20px;
    font-size:.75rem; font-weight:600; margin:.1rem;
}
.pill-purple { background:var(--primary-lt); color:var(--primary); }
.pill-green  { background:#D1FAE5;           color:#065F46; }
.pill-red    { background:#FEE2E2;           color:#991B1B; }

/* ── Language toggle ── */
.lang-btn { text-align:right; margin-bottom:1rem; }

/* ── Misc cleanup ── */
.stAlert { border-radius: var(--radius) !important; }
footer { display:none; }
#MainMenu { display:none; }
.stDeployButton { display:none; }

/* Garde le header transparent mais conserve le bouton sidebar ≡ */
header[data-testid="stHeader"] {
    background: transparent !important;
    border-bottom: none !important;
    box-shadow: none !important;
}
/* Cache le contenu Streamlit du header sauf le bouton toggle sidebar */
header[data-testid="stHeader"] > * { opacity: 0; pointer-events: none; }
header[data-testid="stHeader"] button[kind="header"] { opacity: 1 !important; pointer-events: all !important; }
/* Style du bouton toggle pour qu'il soit élégant */
header[data-testid="stHeader"] button[kind="header"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--primary) !important;
    box-shadow: var(--shadow) !important;
}
header[data-testid="stHeader"] button[kind="header"]:hover {
    background: var(--primary-lt) !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MODEL LOAD
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    p = os.path.join(os.path.dirname(__file__), '03_models', 'student_failure_model_champion.pkl')
    return joblib.load(p) if os.path.exists(p) else None

model = load_model()

MODEL_COLS = [
    'age','gpa_anterieur','charge_cours','frequence_devoirs_par_semaine',
    'temps_trajet_ecole_min','Ratio_Etude_Divertissement','Effort_vs_Resultat',
    'diet_quality','qualite_environnement_etude','niveau_education_parents',
    'delai_remise_devoirs','collaboration_camarades','categorie_temps_etude',
    'gender_Male','gender_Other',
    'type_contenu_internet_Jeux en ligne','type_contenu_internet_Mixte',
    'type_contenu_internet_Recherche academique','type_contenu_internet_Reseaux sociaux',
    'type_contenu_internet_Streaming video',
    'statut_bourse_Oui','part_time_job_Yes','recours_tutorat_Oui',
    'extracurricular_participation_Yes',
    'type_contenu_reseaux_sociaux_Educatif','type_contenu_reseaux_sociaux_Jeux',
    'type_contenu_reseaux_sociaux_Mixte','type_contenu_reseaux_sociaux_Reseaux professionnels',
    'internet_quality_Good','internet_quality_Poor',
]

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    # Logo strip
    st.markdown("""
    <div class="sidebar-logo">
      <h2>🎓 EduRisk</h2>
      <p>AI-Powered Dropout Detection</p>
    </div>
    """, unsafe_allow_html=True)

    # Language toggle
    lang_col1, lang_col2 = st.columns(2)
    with lang_col1:
        if st.button("🇫🇷 FR", use_container_width=True):
            st.session_state["lang"] = "fr"
    with lang_col2:
        if st.button("🇬🇧 EN", use_container_width=True):
            st.session_state["lang"] = "en"

    lang = st.session_state.get("lang", "fr")
    T = LANGS[lang]

    # Navigation
    nav_fr = ["🏠 Tableau de bord", "🔍 Analyse étudiant", "📊 Statistiques", "💡 Recommandations", "⚙️ Paramètres"]
    nav_en = ["🏠 Dashboard", "🔍 Student Analysis", "📊 Statistics", "💡 Recommendations", "⚙️ Settings"]
    pages = nav_fr if lang == "fr" else nav_en
    
    st.markdown("""
    <style>
    div[role="radiogroup"] > label {
        padding: .5rem .8rem; border-radius: 10px; margin-bottom: .2rem;
        transition: background .15s; cursor: pointer;
    }
    div[role="radiogroup"] > label:hover {
        background: var(--primary-lt); color: var(--primary);
    }
    div[role="radiogroup"] > label > div:first-child { display: none; }
    div[role="radiogroup"] > label > div:last-child {
        font-size: .88rem; font-weight: 500; color: #4B5563; width: 100%;
    }
    div[role="radiogroup"] > label[data-checked="true"] {
        background: var(--primary-lt); font-weight: 700;
    }
    div[role="radiogroup"] > label[data-checked="true"] > div:last-child {
        color: var(--primary) !important;
    }
    </style>
    """, unsafe_allow_html=True)
    
    page = st.radio("Navigation", pages, label_visibility="collapsed")
    st.markdown("---")

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def build_features(age, gpa, charge, devoirs, etude, ecran, trajet,
                   genre_en, bourse, partiel, env, diet, tutorat, extra,
                   delai, collab, internet_use, inet_q, social_c, edu_p, lang):
    ratio = etude / (ecran + 1)
    effort = gpa / (etude + 1)

    diet_v  = {"fr":{"Mauvaise":-1.5,"Passable":-.5,"Bonne":.5,"Excellente":1.5},
               "en":{"Poor":-1.5,"Fair":-.5,"Good":.5,"Excellent":1.5}}[lang].get(diet, 0)
    env_v   = {"fr":{"Mauvais":-1.5,"Moyen":-.5,"Bon":.5,"Excellent":1.5},
               "en":{"Poor":-1.5,"Fair":-.5,"Good":.5,"Excellent":1.5}}[lang].get(env, 0)
    delai_v = {"fr":{"Souvent en retard":-1,"Parfois":0,"Toujours à l'heure":1},
               "en":{"Often late":-1,"Sometimes":0,"Always on time":1}}[lang].get(delai, 0)
    collab_v= {"fr":{"Jamais":-1.5,"Rarement":-.5,"Souvent":.5,"Toujours":1.5},
               "en":{"Never":-1.5,"Rarely":-.5,"Often":.5,"Always":1.5}}[lang].get(collab, 0)
    edu_v   = {"fr":{"Primaire":-2,"Secondaire":-1,"Baccalauréat":0,"Licence":1,"Master/Doctorat":2},
               "en":{"Primary":-2,"Secondary":-1,"High school":0,"Bachelor":1,"Master/PhD":2}}[lang].get(edu_p, 0)

    # Internet mapping to English key
    inet_map = {"Recherche académique":"academic","Academic research":"academic",
                "Réseaux sociaux":"social","Social media":"social",
                "Streaming":"streaming","Jeux en ligne":"gaming","Online gaming":"gaming","Mixte":"mixed","Mixed":"mixed"}
    inet_en = inet_map.get(internet_use,"academic")

    social_map = {"Éducatif":"educ","Educational":"educ","Jeux":"jeux","Gaming":"jeux",
                  "Mixte":"mixte","Mixed":"mixte","Réseaux pro":"pro","Professional networks":"pro",
                  "Divertissement":"div","Entertainment":"div"}
    social_en = social_map.get(social_c,"mixte")

    inet_q_map = {"Mauvaise":"poor","Poor":"poor","Bonne":"good","Good":"good","Excellente":"exc","Excellent":"exc"}
    inet_q_en = inet_q_map.get(inet_q,"good")

    row = {
        'age':(age-21)/3,'gpa_anterieur':(gpa-2.5)/.8,'charge_cours':(charge-4)/1.5,
        'frequence_devoirs_par_semaine':(devoirs-3)/1.5,'temps_trajet_ecole_min':(trajet-30)/20,
        'Ratio_Etude_Divertissement':ratio,'Effort_vs_Resultat':effort,
        'diet_quality':diet_v,'qualite_environnement_etude':env_v,
        'niveau_education_parents':edu_v,'delai_remise_devoirs':delai_v,
        'collaboration_camarades':collab_v,'categorie_temps_etude':(etude-3.5)/2,
        'gender_Male':1.0 if genre_en=="Male" else 0.0,
        'gender_Other':1.0 if genre_en=="Other" else 0.0,
        'type_contenu_internet_Jeux en ligne':1.0 if inet_en=="gaming" else 0.0,
        'type_contenu_internet_Mixte':1.0 if inet_en=="mixed" else 0.0,
        'type_contenu_internet_Recherche academique':1.0 if inet_en=="academic" else 0.0,
        'type_contenu_internet_Reseaux sociaux':1.0 if inet_en=="social" else 0.0,
        'type_contenu_internet_Streaming video':1.0 if inet_en=="streaming" else 0.0,
        'statut_bourse_Oui':1.0 if bourse else 0.0,
        'part_time_job_Yes':1.0 if partiel else 0.0,
        'recours_tutorat_Oui':1.0 if tutorat else 0.0,
        'extracurricular_participation_Yes':1.0 if extra else 0.0,
        'type_contenu_reseaux_sociaux_Educatif':1.0 if social_en=="educ" else 0.0,
        'type_contenu_reseaux_sociaux_Jeux':1.0 if social_en=="jeux" else 0.0,
        'type_contenu_reseaux_sociaux_Mixte':1.0 if social_en=="mixte" else 0.0,
        'type_contenu_reseaux_sociaux_Reseaux professionnels':1.0 if social_en=="pro" else 0.0,
        'internet_quality_Good':1.0 if inet_q_en=="good" else 0.0,
        'internet_quality_Poor':1.0 if inet_q_en=="poor" else 0.0,
    }
    return pd.DataFrame([row], columns=MODEL_COLS)


def risk_gauge_fig(prob):
    """Clean semi-circular gauge with gradient arc."""
    fig, ax = plt.subplots(figsize=(4.5, 2.8), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    theta = np.linspace(0, np.pi, 300)
    color = '#10B981' if prob < .4 else ('#F59E0B' if prob < .7 else '#EF4444')
    bg_color = '#EDE9FE'

    # Track
    ax.fill_between(theta, .55, 1.0, color=bg_color)
    # Filled arc
    filled = np.linspace(0, np.pi * prob, 300)
    ax.fill_between(filled, .55, 1.0, color=color, alpha=.9)
    # Needle
    a = np.pi * prob
    ax.plot([a, a], [.3, .9], color='#1E1B4B', lw=3, solid_capstyle='round')
    ax.plot([a], [.3], 'o', color='#1E1B4B', ms=8)
    # Label
    ax.text(np.pi/2, .22, f"{prob*100:.1f}%",
            ha='center', va='center', fontsize=22, fontweight='800',
            color=color, transform=ax.transData)
    ax.text(np.pi/2, .05, "risk", ha='center', va='center',
            fontsize=9, color='#6B7280', transform=ax.transData)

    ax.set_yticks([]); ax.set_xticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlim(0, np.pi); ax.set_ylim(0, 1.15)
    plt.tight_layout(pad=0)
    return fig


def factors_fig(gpa, etude, ecran, trajet, partiel, env, tutorat, lang):
    env_risk = {"fr":{"Mauvais":.8,"Moyen":.45,"Bon":.15,"Excellent":.0},
                "en":{"Poor":.8,"Fair":.45,"Good":.15,"Excellent":.0}}.get(lang,{}).get(env,.2)
    factors = {
        "GPA": max(0, (3.2-gpa)/4),
        (T["etude"] if lang=="fr" else "Study"): max(0,(4.5-etude)/7),
        (T["ecran"] if lang=="fr" else "Screen"): ecran/12,
        (T["trajet"] if lang=="fr" else "Commute"): trajet/120,
        (T["tutorat"] if lang=="fr" else "Tutoring"): 0.0 if tutorat else 0.35,
        (T["env"] if lang=="fr" else "Env"): env_risk,
        (T["partiel"] if lang=="fr" else "Part-time"): .55 if partiel else 0,
    }
    labels = list(factors.keys())
    vals   = [min(v, 1.0) for v in factors.values()]
    colors = ['#EF4444' if v>.55 else '#F59E0B' if v>.25 else '#10B981' for v in vals]

    fig, ax = plt.subplots(figsize=(6, 3.2))
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    bars = ax.barh(labels, vals, color=colors, height=.55, edgecolor='none')
    ax.set_xlim(0, 1)
    ax.tick_params(colors='#374151', labelsize=8.5)
    ax.set_xlabel("Niveau de risque →", color='#9CA3AF', fontsize=8)
    for spine in ax.spines.values(): spine.set_color('#E8EAF6')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout(pad=.4)
    return fig


def get_recs(prob, gpa, etude, tutorat, ecran, trajet, partiel, env, lang):
    T2 = LANGS[lang]
    recs = []
    if gpa < 2.0:
        recs.append(("🚨", "urgent",
            "GPA critique" if lang=="fr" else "Critical GPA",
            "Suivi personnalisé et tutorat renforcé à mettre en place immédiatement." if lang=="fr"
            else "Immediate personalised follow-up and intensive tutoring."))
    if etude < 2.0:
        recs.append(("⏱️","medium",
            "Temps d'étude insuffisant" if lang=="fr" else "Insufficient study time",
            "Proposer un emploi du temps collaboratif et des espaces dédiés." if lang=="fr"
            else "Offer a shared study schedule and dedicated quiet spaces."))
    if not tutorat and prob > 0.4:
        recs.append(("📚","medium",
            "Pas de tutorat activé" if lang=="fr" else "No tutoring",
            "Orienter vers le service de tutorat de l'établissement." if lang=="fr"
            else "Refer the student to the institution's tutoring service."))
    if ecran > 6.5:
        recs.append(("📱","medium",
            f"Temps d'écran élevé ({ecran:.0f}h/j)" if lang=="fr" else f"High screen time ({ecran:.0f}h/d)",
            "Ateliers de gestion du temps numérique recommandés." if lang=="fr"
            else "Digital time-management workshops recommended."))
    if partiel and prob > 0.5:
        recs.append(("💼","medium",
            "Charge liée à l'emploi" if lang=="fr" else "Job-related burden",
            "Vérifier l'impact de l'emploi sur le planning académique." if lang=="fr"
            else "Assess the impact of the job on the academic schedule."))
    if env in (["Mauvais","Moyen"] if lang=="fr" else ["Poor","Fair"]):
        recs.append(("🏫","medium",
            "Environnement d'étude défavorable" if lang=="fr" else "Poor study environment",
            "Proposer l'accès à la BU ou à des espaces collectifs." if lang=="fr"
            else "Offer access to library or shared study spaces."))
    if trajet > 60:
        recs.append(("🚌","medium",
            f"Long trajet ({trajet} min)" if lang=="fr" else f"Long commute ({trajet} min)",
            "Informer sur les options de logement ou de cours hybrides." if lang=="fr"
            else "Inform about housing options or hybrid courses."))
    if prob < 0.3:
        recs.append(("✅","good",
            "Profil rassurant" if lang=="fr" else "Encouraging profile",
            "Encourager et maintenir les bonnes habitudes actuelles." if lang=="fr"
            else "Encourage and sustain the current good habits."))
    return recs


# ─────────────────────────────────────────────
# MAIN PAGE
# ─────────────────────────────────────────────
lang = st.session_state.get("lang", "fr")
T    = LANGS[lang]

# Header
st.markdown(f"""
<div class="page-header">
  <h1>🎓 {T['subtitle']}</h1>
  <p>{T['tagline']}</p>
</div>
""", unsafe_allow_html=True)

if not model:
    st.error(T["model_missing"])
    st.stop()

# ── ROUTAGE ──────────────────────────────────
is_home = (page == pages[0])
is_analyse = (page == pages[1])
is_stats = (page == pages[2])
is_recs = (page == pages[3])
is_params = (page == pages[4])

if is_home:
    c1, c2, c3 = st.columns(3)
    # Icon backgrounds
    cards_data = [
        ("🤖", "#EDE9FE", "#7C3AED", T["card_ia"],   T["card_ia_desc"]),
        ("🔒", "#E0E7FF", "#4F46E5", T["card_safe"], T["card_safe_desc"]),
        ("💡", "#FEF3C7", "#D97706", T["card_xai"],  T["card_xai_desc"]),
    ]
    for col, (ico, bg, clr, ttl, dsc) in zip([c1, c2, c3], cards_data):
        with col:
            st.markdown(f"""
            <div class="feature-card">
              <div class="feature-icon" style="background:{bg}">{ico}</div>
              <div class="feature-title" style="color:{clr}">{ttl}</div>
              <div class="feature-desc">{dsc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # How it works
    st.markdown(f"""
    <div class="content-card">
      <div class="card-title">{T["how_title"]}</div>
      <div style="display:flex;gap:2rem;align-items:flex-start;flex-wrap:wrap">
        <div style="flex:1;min-width:160px;text-align:center">
          <div style="width:44px;height:44px;border-radius:50%;background:#EDE9FE;color:#7C3AED;
                      font-size:1.2rem;font-weight:800;display:flex;align-items:center;justify-content:center;margin:0 auto .7rem">1</div>
          <div style="font-size:.88rem;color:#374151">{T["step1"]}</div>
        </div>
        <div style="flex:1;min-width:160px;text-align:center">
          <div style="width:44px;height:44px;border-radius:50%;background:#EDE9FE;color:#7C3AED;
                      font-size:1.2rem;font-weight:800;display:flex;align-items:center;justify-content:center;margin:0 auto .7rem">2</div>
          <div style="font-size:.88rem;color:#374151">{T["step2"]}</div>
        </div>
        <div style="flex:1;min-width:160px;text-align:center">
          <div style="width:44px;height:44px;border-radius:50%;background:#EDE9FE;color:#7C3AED;
                      font-size:1.2rem;font-weight:800;display:flex;align-items:center;justify-content:center;margin:0 auto .7rem">3</div>
          <div style="font-size:.88rem;color:#374151">{T["step3"]}</div>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

elif is_analyse:
    st.markdown(f"### 🔍 {pages[1].split(' ', 1)[1]}")
    st.markdown(f"<p style='color:var(--muted); font-size:1.05rem;'>Renseignez le profil de l'étudiant via le formulaire ci-dessous puis analysez les facteurs de risque.</p>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    
    with st.form("analyse_form", border=True):
        st.markdown(f"<div class='card-title'>{T['section_academic']}</div>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            age       = st.number_input(T["age"], min_value=16, max_value=30, value=20)
            charge    = st.number_input(T["charge"], min_value=1, max_value=8, value=4)
            etude     = st.number_input(T["etude"], min_value=0.0, max_value=12.0, value=3.0, step=0.5)
            trajet    = st.number_input(T["trajet"], min_value=0, max_value=120, value=30)
        with col2:
            gpa       = st.number_input(T["gpa"], min_value=0.0, max_value=4.0, value=2.5, step=0.1)
            devoirs   = st.number_input(T["devoirs"], min_value=0, max_value=7, value=3)
            ecran     = st.number_input(T["ecran"], min_value=0.0, max_value=12.0, value=4.0, step=0.5)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"<div class='card-title'>{T['section_life']}</div>", unsafe_allow_html=True)
        col3, col4 = st.columns(2)
        with col3:
            genre_opts = {"fr": ["Femme","Homme","Autre"], "en": ["Female","Male","Other"]}
            genre     = st.selectbox(T["genre"], genre_opts[lang])
            genre_en  = {"Femme":"Female","Homme":"Male","Autre":"Other","Female":"Female","Male":"Male","Other":"Other"}.get(genre,"Female")
            
            env_opts  = {"fr":["Mauvais","Moyen","Bon","Excellent"],    "en":["Poor","Fair","Good","Excellent"]}
            env       = st.selectbox(T["env"],  env_opts[lang], index=2)
            
            delai_opts  = {"fr":["Souvent en retard","Parfois","Toujours à l'heure"], "en":["Often late","Sometimes","Always on time"]}
            delai     = st.selectbox(T["delai"],  delai_opts[lang],  index=1)
            
            st.markdown("<br>", unsafe_allow_html=True)
            bourse    = st.checkbox(T["bourse"],  value=False)
            tutorat   = st.checkbox(T["tutorat"], value=False)
        with col4:
            diet_opts = {"fr":["Mauvaise","Passable","Bonne","Excellente"], "en":["Poor","Fair","Good","Excellent"]}
            diet      = st.selectbox(T["diet"], diet_opts[lang], index=2)
            
            collab_opts = {"fr":["Jamais","Rarement","Souvent","Toujours"],           "en":["Never","Rarely","Often","Always"]}
            collab    = st.selectbox(T["collab"], collab_opts[lang], index=2)
            
            st.markdown("<br>", unsafe_allow_html=True)
            partiel   = st.checkbox(T["partiel"], value=False)
            extra     = st.checkbox(T["extra"],   value=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"<div class='card-title'>{T['section_digital']}</div>", unsafe_allow_html=True)
        col5, col6 = st.columns(2)
        with col5:
            internet_opts = {"fr":["Recherche académique","Réseaux sociaux","Streaming","Jeux en ligne","Mixte"],
                             "en":["Academic research","Social media","Streaming","Online gaming","Mixed"]}
            internet_use = st.selectbox(T["internet_usage"], internet_opts[lang])
            
            edu_p_opts    = {"fr":["Primaire","Secondaire","Baccalauréat","Licence","Master/Doctorat"],
                             "en":["Primary","Secondary","High school","Bachelor","Master/PhD"]}
            edu_p        = st.selectbox(T["edu_p"],          edu_p_opts[lang], index=2)
        with col6:
            inet_q_opts   = {"fr":["Mauvaise","Bonne","Excellente"], "en":["Poor","Good","Excellent"]}
            inet_q       = st.selectbox(T["internet_q"],     inet_q_opts[lang], index=1)
            
            social_opts   = {"fr":["Éducatif","Jeux","Mixte","Réseaux pro","Divertissement"],
                             "en":["Educational","Gaming","Mixed","Professional networks","Entertainment"]}
            social_c     = st.selectbox(T["social_c"],       social_opts[lang])
            
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.form_submit_button(f"🔮 {T['btn_analyze']}", use_container_width=True)

    if predict_btn:
        st.markdown("---")
        X = build_features(age, gpa, charge, devoirs, etude, ecran, trajet,
                           genre_en, bourse, partiel, env, diet, tutorat, extra,
                           delai, collab, internet_use, inet_q, social_c, edu_p, lang)
        prob = model.predict_proba(X)[0, 1]

        risk_lbl   = T["risk_low"] if prob < .4 else T["risk_medium"] if prob < .7 else T["risk_high"]
        risk_cls   = "low" if prob < .4 else "medium" if prob < .7 else "high"
        badge_col  = "#10B981" if prob < .4 else "#F59E0B" if prob < .7 else "#EF4444"

        # ── ROW 1 : Dashboard metrics ──
        # Simplify the gauge and verdict into a very clean top row
        col_verdict, col_gauge, col_kpis = st.columns([1.5, 1.2, 2.5])

        with col_verdict:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"""
            <div style="background:transparent; border:none; padding:1rem 0;">
                <div style="font-size:1.6rem; font-weight:800; letter-spacing:-0.5px; color:{badge_col}; margin-bottom:0.3rem;">{risk_lbl}</div>
                <div style="font-size:1.05rem; color:var(--text); font-weight:600;">{T['prob_label']} : <span style="color:{badge_col}">{prob*100:.1f} %</span></div>
            </div>
            """, unsafe_allow_html=True)

        with col_gauge:
            fig_g = risk_gauge_fig(prob)
            st.pyplot(fig_g, use_container_width=True)
            plt.close()

        with col_kpis:
            st.markdown("<br>", unsafe_allow_html=True)
            k1, k2, k3 = st.columns(3)
            kpis = [
                ("📈", f"{gpa:.1f}/4", "GPA"),
                ("📖", f"{etude:.0f}h", T["etude"].split("/")[0].strip() if "/" in T["etude"] else T["etude"]),
                ("🎓", "✔" if tutorat else "✘", T["tutorat"]),
            ]
            for col, (icon, val, lbl) in zip([k1, k2, k3], kpis):
                clr = "#10B981" if val == "✔" else "#EF4444" if val == "✘" else "#7C3AED"
                with col:
                    st.markdown(f"""
                    <div style="padding: 1.2rem 1rem; border-left: 3px solid {clr}; background: #FFFFFF; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); text-align: left; display:flex; gap:1rem; align-items:center;">
                      <div style="font-size:1.8rem; line-height:1;">{icon}</div>
                      <div>
                          <div style="font-size:1.5rem; font-weight:800; color:var(--text); line-height:1;">{val}</div>
                          <div style="font-size:0.75rem; color:var(--muted); margin-top:0.3rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em;">{lbl}</div>
                      </div>
                    </div>""", unsafe_allow_html=True)

        st.markdown("<br><br>", unsafe_allow_html=True)

        # ── ROW 2 : Insights & Recommendations (Clean layout) ──
        c_left, c_right = st.columns([1.1, 1])

        with c_left:
            st.markdown(f"<h4 style='color:var(--text); font-weight:800; font-size:1.1rem; margin-bottom:1.5rem; border-bottom:1px solid #E8EAF6; padding-bottom:0.8rem;'>{T['factors_title']}</h4>", unsafe_allow_html=True)
            fig_f = factors_fig(gpa, etude, ecran, trajet, partiel, env, tutorat, lang)
            st.pyplot(fig_f, use_container_width=True)
            plt.close()

        with c_right:
            st.markdown(f"<h4 style='color:var(--text); font-weight:800; font-size:1.1rem; margin-bottom:1.5rem; border-bottom:1px solid #E8EAF6; padding-bottom:0.8rem;'>{T['rec_title']}</h4>", unsafe_allow_html=True)
            recs = get_recs(prob, gpa, etude, tutorat, ecran, trajet, partiel, env, lang)
            rec_html = "<div style='display:flex; flex-direction:column; gap:0.8rem;'>"
            for icon, css, title, detail in recs:
                border_col = "#EF4444" if css=="urgent" else "#F59E0B" if css=="medium" else "#10B981"
                bg_col = "#FEF2F2" if css=="urgent" else "#FFFBEB" if css=="medium" else "#ECFDF5"
                rec_html += f"""
                <div style="display:flex; gap:1.2rem; align-items:flex-start; padding:1.2rem; background:transparent; border:1px solid #E8EAF6; border-left:4px solid {border_col}; border-radius:8px;">
                  <div style="font-size:1.5rem; background:{bg_col}; width:40px; height:40px; border-radius:8px; display:flex; align-items:center; justify-content:center;">{icon}</div>
                  <div>
                      <div style="font-weight:700; color:var(--text); font-size:1rem; margin-bottom:0.3rem;">{title}</div>
                      <div style="color:var(--muted); font-size:0.9rem; line-height:1.5;">{detail}</div>
                  </div>
                </div>"""
            rec_html += "</div>"
            st.markdown(rec_html, unsafe_allow_html=True)

        st.markdown("<br><hr style='border:none; border-top:1px dashed var(--border); margin: 3rem 0;'><br>", unsafe_allow_html=True)

        # ── ROW 3 : Sleek What-If Simulations ──
        st.markdown(f"<h4 style='color:var(--text); font-weight:800; font-size:1.1rem; margin-bottom:2rem; text-align:center;'>{T['sim_title']}</h4>", unsafe_allow_html=True)

        scenarios_def = [
            ("+1h étude/j" if lang=="fr" else "+1h study/d", "etude", etude+1),
            ("Tutorat activé" if lang=="fr" else "Tutoring on", "tutorat", True),
            ("GPA +0.5", "gpa", min(gpa+0.5, 4.0)),
        ]

        sim_cols = st.columns(3)
        for col_s, (s_name, s_key, s_val) in zip(sim_cols, scenarios_def):
            kwargs = dict(age=age,gpa=gpa,charge=charge,devoirs=devoirs,etude=etude,ecran=ecran,
                          trajet=trajet,genre_en=genre_en,bourse=bourse,partiel=partiel,env=env,
                          diet=diet,tutorat=tutorat,extra=extra,delai=delai,collab=collab,
                          internet_use=internet_use,inet_q=inet_q,social_c=social_c,edu_p=edu_p,lang=lang)
            kwargs[s_key] = s_val
            X_sim = build_features(**kwargs)
            new_p = model.predict_proba(X_sim)[0, 1]
            delta = new_p - prob
            arrow = "↓" if delta < 0 else "↑"
            dcol  = "#10B981" if delta < 0 else "#EF4444"
            if abs(delta) < 0.001: arrow, dcol = "→", "#6B7280"

            with col_s:
                st.markdown(f"""
                <div style="padding:1.4rem; background:transparent; border-radius:8px; border:1px solid #E8EAF6; text-align:center;">
                  <div style="font-size:0.9rem; color:var(--text); font-weight:700; margin-bottom:1.2rem;">{s_name}</div>
                  <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div style="text-align:center; flex:1;">
                       <div style="font-size:0.75rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em; margin-bottom:0.2rem;">{T['sim_before']}</div>
                       <div style="font-size:1.2rem; font-weight:800; color:var(--text);">{prob*100:.1f}%</div>
                    </div>
                    <div style="font-size:1.4rem; font-weight:900; color:{dcol}; padding:0 0.5rem;">{arrow}</div>
                    <div style="text-align:center; flex:1;">
                       <div style="font-size:0.75rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em; margin-bottom:0.2rem;">{T['sim_after']}</div>
                       <div style="font-size:1.2rem; font-weight:800; color:{dcol};">{new_p*100:.1f}%</div>
                    </div>
                  </div>
                </div>""", unsafe_allow_html=True)

else:
    st.markdown(f"<div class='content-card' style='text-align:center;padding:4rem;'><h3>🚧 En construction ({page})</h3><p style='color:gray;'>Cette section sera bientôt disponible.</p></div>", unsafe_allow_html=True)

# Footer
st.markdown(f"""
<div style="text-align:center;margin-top:3rem;color:#D1D5DB;font-size:.78rem;
            border-top:1px solid #E8EAF6;padding-top:1rem">
  {T["footer"]}
</div>""", unsafe_allow_html=True)

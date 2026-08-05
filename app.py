"""
================================================================================
  app.py — Interface Streamlit pour la détection de fake news
================================================================================
  Interface utilisateur permettant de :
    - Choisir entre le modèle LSTM et CNN 1D
    - Tester des exemples prédéfinis
    - Saisir un texte libre
    - Obtenir la prédiction (Fake / Real) avec une probabilité
    - Visualiser le résultat avec une barre de progression

  LANCEMENT (après avoir exécuté train_and_evaluate.py) :
    Dans Google Colab :
      !pip install streamlit pyngrok
      !streamlit run app.py &
      from pyngrok import ngrok
      public_url = ngrok.connect(8501)
      print(public_url)

    En local :
      streamlit run app.py
================================================================================
"""

import pickle
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model

# Import du prétraitement
from data_preprocessing import preprocess_single_text, TOKENIZER_PATH


# ─── Configuration de la page Streamlit ──────────────────────────────────────
st.set_page_config(
    page_title = "Fake News Detector",
    page_icon  = "🔍",
    layout     = "centered"
)


# ─── Exemples prédéfinis pour tester rapidement ───────────────────────────────
EXAMPLE_TEXTS = {
    "📰 Exemple VRAI — Science": (
        "Scientists at NASA have confirmed the discovery of water ice on the lunar surface "
        "near the south pole of the Moon. The findings, published in Nature Astronomy, "
        "suggest the presence of significant water deposits that could support future "
        "human missions. The research used data from the Lunar Reconnaissance Orbiter "
        "and was peer-reviewed by independent experts."
    ),
    "📰 Exemple VRAI — Politique": (
        "The Federal Reserve raised interest rates by 0.25 percentage points on Wednesday, "
        "marking the tenth consecutive rate hike as the central bank continues its fight "
        "against inflation. Chairman Jerome Powell stated that the decision was unanimous "
        "and reflects the committee's commitment to returning inflation to the 2% target."
    ),
    "⚠️ Exemple FAKE — Santé": (
        "SHOCKING: Doctors don't want you to know this secret cure! A miracle herb found "
        "only in the Himalayas can cure cancer, diabetes, and COVID-19 in just 3 days! "
        "Big Pharma is desperately trying to hide this information from the public. "
        "Share this before it gets deleted!! The government is suppressing the TRUTH!"
    ),
    "⚠️ Exemple FAKE — Politique": (
        "BREAKING: Anonymous insider reveals that the entire election was rigged by secret "
        "globalist elites working behind the scenes. Millions of fraudulent ballots were "
        "found hidden in warehouses across the country. The mainstream media refuses to "
        "report this scandal. Patriots must rise up and expose the deep state conspiracy!"
    ),
}


# ─── Chargement du tokenizer (mis en cache pour éviter de le recharger) ───────
@st.cache_resource
def load_tokenizer():
    """Charge le tokenizer depuis le fichier pickle sauvegardé."""
    with open(TOKENIZER_PATH, "rb") as f:
        return pickle.load(f)


# ─── Chargement d'un modèle (mis en cache) ────────────────────────────────────
@st.cache_resource
def load_selected_model(model_name: str):
    """
    Charge le modèle Keras sauvegardé.
    model_name : "LSTM" ou "CNN"
    """
    path = f"best_model_{model_name.lower()}.h5"
    return load_model(path)


# ─── Fonction de prédiction ───────────────────────────────────────────────────
def predict(text: str, model, tokenizer) -> tuple[str, float]:
    """
    Prédit si un article est Fake ou Real.

    Retourne :
        label       : "FAKE" ou "REAL"
        confidence  : probabilité de la classe prédite (0 à 1)
    """
    # Prétraitement du texte saisi
    padded_sequence = preprocess_single_text(text, tokenizer)

    # Prédiction : le modèle renvoie une probabilité entre 0 et 1
    # > 0.5 → Real (1), ≤ 0.5 → Fake (0)
    raw_probability = float(model.predict(padded_sequence, verbose=0)[0][0])

    if raw_probability >= 0.5:
        label      = "REAL"
        confidence = raw_probability           # confiance que c'est Real
    else:
        label      = "FAKE"
        confidence = 1.0 - raw_probability    # confiance que c'est Fake

    return label, confidence


# ─── Interface Streamlit ──────────────────────────────────────────────────────

def main():
    # ── En-tête ───────────────────────────────────────────────────────────────
    st.title("🔍 Fake News Detector")
    st.markdown(
        "Détectez si un article de presse est **réel ou une fake news** "
        "grâce à des modèles de Deep Learning (LSTM & CNN 1D)."
    )
    st.divider()

    # ── Chargement du tokenizer ───────────────────────────────────────────────
    try:
        tokenizer = load_tokenizer()
    except FileNotFoundError:
        st.error(
            "❌ Le fichier `tokenizer.pkl` est introuvable. "
            "Veuillez d'abord exécuter `train_and_evaluate.py`."
        )
        st.stop()

    # ── Sélection du modèle ───────────────────────────────────────────────────
    st.subheader("⚙️ Configuration")
    model_choice = st.selectbox(
        "Choisissez le modèle de prédiction :",
        options=["LSTM", "CNN"],
        help="LSTM : meilleur pour le contexte global | CNN : plus rapide, patterns locaux"
    )

    # Chargement du modèle sélectionné
    try:
        model = load_selected_model(model_choice)
        st.success(f"✅ Modèle **{model_choice}** chargé avec succès.")
    except (OSError, FileNotFoundError):
        st.error(
            f"❌ Le modèle `best_model_{model_choice.lower()}.h5` est introuvable. "
            "Veuillez d'abord exécuter `train_and_evaluate.py`."
        )
        st.stop()

    st.divider()

    # ── Exemples prédéfinis ───────────────────────────────────────────────────
    st.subheader("📋 Exemples de test")
    example_choice = st.selectbox(
        "Sélectionnez un exemple prédéfini (optionnel) :",
        options=["— Saisir mon propre texte —"] + list(EXAMPLE_TEXTS.keys())
    )

    # ── Zone de saisie de texte ───────────────────────────────────────────────
    st.subheader("✍️ Texte de l'article")

    # Si l'utilisateur a sélectionné un exemple, on pré-remplit la zone
    if example_choice != "— Saisir mon propre texte —":
        default_text = EXAMPLE_TEXTS[example_choice]
    else:
        default_text = ""

    user_text = st.text_area(
        label       = "Collez ou saisissez le texte de l'article ici :",
        value       = default_text,
        height      = 200,
        placeholder = "Ex : Scientists have discovered a new exoplanet..."
    )

    # ── Bouton d'analyse ──────────────────────────────────────────────────────
    analyze_button = st.button("🔍 Analyser", type="primary", use_container_width=True)

    # ── Affichage du résultat ─────────────────────────────────────────────────
    if analyze_button:
        if not user_text.strip():
            st.warning("⚠️ Veuillez entrer un texte avant de lancer l'analyse.")
        elif len(user_text.split()) < 10:
            st.warning("⚠️ Le texte est trop court. Veuillez saisir au moins 10 mots.")
        else:
            with st.spinner("Analyse en cours..."):
                label, confidence = predict(user_text, model, tokenizer)

            st.divider()
            st.subheader("📊 Résultat de l'analyse")

            # Affichage coloré selon le résultat
            if label == "FAKE":
                st.error(f"## ⚠️ FAKE NEWS détectée")
                result_color = "🔴"
            else:
                st.success(f"## ✅ Article RÉEL")
                result_color = "🟢"

            # Affichage de la fiabilité
            fiabilite = round(confidence * 100, 1)
            st.markdown(f"**{result_color} Fiabilité estimée à : {fiabilite}%**")

            # Barre de progression de la confiance
            st.progress(confidence)

            # Informations supplémentaires
            st.info(
                f"🤖 **Modèle utilisé :** {model_choice}  \n"
                f"📌 **Prédiction :** {label}  \n"
                f"📈 **Score de confiance :** {fiabilite}%"
            )

            # Note pédagogique
            with st.expander("ℹ️ Comment interpréter ce résultat ?"):
                st.markdown(
                    f"""
                    Le modèle **{model_choice}** analyse le texte mot par mot et renvoie
                    une **probabilité entre 0 et 1** :
                    - **Proche de 1** → Article probablement **réel**
                    - **Proche de 0** → Article probablement **faux (fake)**

                    La **fiabilité estimée** représente le niveau de certitude du modèle.
                    Un score de **{fiabilite}%** signifie que le modèle est à **{fiabilite}%**
                    sûr de sa prédiction.

                    ⚠️ *Ce résultat est donné à titre indicatif. Un humain doit toujours
                    vérifier les informations auprès de sources fiables.*
                    """
                )

    # ── Pied de page ──────────────────────────────────────────────────────────
    st.divider()
    st.caption(
        "🎓 Projet académique — Deep Learning | LSTM & CNN 1D | Dataset ISOT Fake News"
    )


if __name__ == "__main__":
    main()

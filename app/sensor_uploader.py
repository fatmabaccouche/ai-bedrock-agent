import streamlit as st
import pandas as pd


def render_csv_uploader(data_container: dict):
    """
    Affiche le widget d'upload CSV et stocke le DataFrame dans
    data_container (dict mutable partage avec sensor_data_analyzer).
    st.xxx (pas st.sidebar.xxx) partout : destine a etre appele DANS un
    st.sidebar.expander() (voir app/ui/sidebar.py) -- meme raison que
    render_pdf_uploader. Le label du file_uploader est maintenant visible
    (plus label_visibility="collapsed") : c'est le seul repere restant
    pour distinguer ce champ de celui du PDF juste au-dessus, l'ancien
    titre "Sensor Data" separe ayant ete retire (redondant avec le titre
    de l'accordeon partage "Data").
    """

    uploaded_file = st.file_uploader(
        "Uploadez un CSV de capteurs",
        type=["csv"],
        key="csv_uploader",
    )

    if uploaded_file is None:
        if data_container.get("filename"):
            st.caption(f"Actif : {data_container['filename']}")
        return

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Erreur de lecture du CSV : {e}")
        return

    data_container["df"] = df
    data_container["filename"] = uploaded_file.name

    st.success(f"'{uploaded_file.name}' chargé ({len(df)} lignes, {len(df.columns)} colonnes).")

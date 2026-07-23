import streamlit as st
import pandas as pd


def render_csv_uploader(data_container: dict):
    """
    Affiche le widget d'upload CSV dans la sidebar et stocke le DataFrame
    dans data_container (dict mutable partage avec sensor_data_analyzer).
    """

    st.sidebar.markdown("""
    <div class="sidebar-section-title" style="margin-top: 20px;">Sensor Data</div>
    """, unsafe_allow_html=True)

    uploaded_file = st.sidebar.file_uploader(
        "Uploadez un CSV de capteurs",
        type=["csv"],
        key="csv_uploader",
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        if data_container.get("filename"):
            st.sidebar.caption(f"Actif : {data_container['filename']}")
        return

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.sidebar.error(f"Erreur de lecture du CSV : {e}")
        return

    data_container["df"] = df
    data_container["filename"] = uploaded_file.name

    st.sidebar.success(f"'{uploaded_file.name}' chargé ({len(df)} lignes, {len(df.columns)} colonnes).")

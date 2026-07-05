import streamlit as st


def render_header():
    """Affiche le header minimaliste."""
    st.markdown("""
    <div class="agent-header">
        <div>
            <h1>Agent IA Autonome</h1>
            <p>AWS Bedrock · LangChain · LangGraph · RAG</p>
        </div>
        <div style="display: flex; gap: 8px; margin-top: 8px;">
            <span class="agent-badge">Nova Lite v1</span>
            <span class="agent-badge">6 outils</span>
            <span class="agent-badge">En ligne</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def load_css(css_path: str):
    """Charge le fichier CSS."""
    try:
        with open(css_path, "r", encoding="utf-8") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass
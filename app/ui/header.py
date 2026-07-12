import streamlit as st


def render_header():
    st.markdown("""
    <div class="agent-header">
        <div class="agent-header-left">
            <div class="agent-dot"></div>
            <div>
                <div class="agent-name">Agent IA Autonome</div>
                <div class="agent-subtitle">AWS Bedrock · LangGraph · RAG</div>
            </div>
        </div>
        <div class="header-badges">
            <span class="header-badge">Nova Lite</span>
            <span class="header-badge">6 tools</span>
            <span class="header-badge">FAISS RAG</span>
        </div>
        <button class="reset-btn" onclick="window.location.reload()">
            Reset
        </button>
    </div>
    """, unsafe_allow_html=True)


def load_css(css_path: str):
    try:
        with open(css_path, "r", encoding="utf-8") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass
import streamlit as st
from app.ui.icons import icon_img


def render_header():
    st.markdown(f"""
    <div class="agent-header">
        <div class="agent-header-left">
            <div class="agent-avatar">{icon_img("robot.png", size=28)}</div>
            <div>
                <div class="agent-name">Agent IA Autonome</div>
                <div class="agent-subtitle">AWS Bedrock · LangGraph · RAG</div>
            </div>
        </div>
        <button class="reset-btn" onclick="window.location.reload()">
            RESET CHAT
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

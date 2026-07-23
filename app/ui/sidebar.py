import time
import streamlit as st
from app.memory import save_user_memory, load_user_memory
from app.rag_uploader import render_pdf_uploader
from app.sensor_uploader import render_csv_uploader
from app.ui.icons import icon, icon_img
from app.ui.tools_meta import TOOLS, GENERAL_TOOLS, ELECTRONICS_TOOLS


def _render_tool_cards(tools):
    for icon_file, name, desc in tools:
        st.sidebar.markdown(f"""
        <div class="resource-card">
            <div class="resource-icon">{icon_img(icon_file, size=24)}</div>
            <div>
                <div class="resource-title">{name}</div>
                <div class="resource-desc">{desc}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)


def render_sidebar(memory_table, user_id: str, vectorstore, INDEX_DIR: str, sensor_data: dict = None):

    st.sidebar.markdown("""
    <div class="sidebar-section-title" style="margin-top: 20px;">General Capabilities</div>
    """, unsafe_allow_html=True)
    _render_tool_cards(GENERAL_TOOLS)

    st.sidebar.markdown("""
    <div class="sidebar-section-title">Electronics & Communication</div>
    """, unsafe_allow_html=True)
    _render_tool_cards(ELECTRONICS_TOOLS)

    st.sidebar.markdown("""
    <div class="sidebar-section-title">Documents</div>
    """, unsafe_allow_html=True)
    render_pdf_uploader(vectorstore, INDEX_DIR)

    if sensor_data is not None:
        render_csv_uploader(sensor_data)

    st.sidebar.markdown("""
    <div class="sidebar-section-title">Memory</div>
    """, unsafe_allow_html=True)

    current_pref = load_user_memory(memory_table, user_id)
    if current_pref and current_pref != "Aucune préférence." and not current_pref.startswith("Erreur"):
        st.sidebar.markdown(f"""
        <div class="resource-card">
            <div class="resource-icon">{icon("star", size=18, color="#FF8C00")}</div>
            <div>
                <div class="resource-title">Saved</div>
                <div class="resource-desc">{current_pref}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    pref = st.sidebar.text_input(
        "preference",
        key="preference_input",
        placeholder="e.g. Answer in English",
        label_visibility="collapsed"
    )

    if st.sidebar.button("Save", key="save_preference_button"):
        if pref.strip():
            save_user_memory(memory_table, user_id, pref)
            st.sidebar.success("Saved.")
        else:
            st.sidebar.warning("Empty.")

    turn_count = st.session_state.get("turn_count", 0)
    msg_count = len(st.session_state.get("messages", []))

    st.sidebar.markdown("""
    <div class="sidebar-section-title">Session</div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown(f"""
    <div class="stats-row">
        <div class="stat-box">
            <div class="stat-number">{turn_count}</div>
            <div class="stat-label">Turns</div>
        </div>
        <div class="stat-box">
            <div class="stat-number">{msg_count}</div>
            <div class="stat-label">Msgs</div>
        </div>
        <div class="stat-box">
            <div class="stat-number">{len(TOOLS)}</div>
            <div class="stat-label">Tools</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.sidebar.button("Clear", key="clear_chat"):
        st.session_state.messages = []
        st.session_state.graphs = {}
        st.session_state.turn_count = 0
        st.session_state.thread_id = f"streamlit-thread-{time.time()}"
        st.rerun()

    if st.sidebar.button("Log out", key="logout_button"):
        # Reinitialise tout l'etat lie au compte/a la conversation en cours
        # pour ne rien laisser fuiter vers la prochaine session connectee
        # (ex: un autre compte sur le meme navigateur).
        for key in (
            "authenticated", "user_email", "user_name",
            "messages", "graphs", "turn_count", "thread_id",
            "current_conv", "_conv_cache",
        ):
            st.session_state.pop(key, None)
        st.rerun()
import time
import streamlit as st
from app.memory import save_user_memory, load_user_memory
from app.rag_uploader import render_pdf_uploader

<div class="stat-number">7</div>
<div class="stat-label">Tools</div>

def render_sidebar(memory_table, user_id: str, vectorstore, INDEX_DIR: str):

    st.sidebar.markdown("""
    <div style="padding: 20px 0 4px 0;">
        <div style="color: #e5e5e5; font-weight: 700; font-size: 15px;
                    letter-spacing: -0.3px;">
            Resources
        </div>
        <div style="color: #404040; font-size: 12px; margin-top: 2px;">
            Tools & documents
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("""
    <div class="sidebar-section-title">Tools</div>
    """, unsafe_allow_html=True)

    tools = [
        ("🌐", "Web Search", "DuckDuckGo + Tavily"),
        ("🗄️", "SQL", "Read-only database"),
        ("👤", "User API", "REST endpoint"),
        ("🌤️", "Weather", "Open-Meteo"),
        ("🐍", "Python", "NumPy · SciPy · Matplotlib"),
        ("📚", "RAG", "FAISS + Amazon Titan"),
        ("📡", "Filter Designer", "Butterworth · Chebyshev · Ellip"),
    ]

    for icon, name, desc in tools:
        st.sidebar.markdown(f"""
        <div class="resource-card">
            <div class="resource-icon">{icon}</div>
            <div>
                <div class="resource-title">{name}</div>
                <div class="resource-desc">{desc}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.sidebar.markdown("""
    <div class="sidebar-section-title">Documents</div>
    """, unsafe_allow_html=True)
    render_pdf_uploader(vectorstore, INDEX_DIR)

    st.sidebar.markdown("""
    <div class="sidebar-section-title">Memory</div>
    """, unsafe_allow_html=True)

    current_pref = load_user_memory(memory_table, user_id)
    if current_pref and current_pref != "Aucune preference.":
        st.sidebar.markdown(f"""
        <div class="resource-card">
            <div class="resource-icon">💾</div>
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
            <div class="stat-number">6</div>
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
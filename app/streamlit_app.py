import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver

from app.agent import (
    create_agent,
    init_vectorstore,
    init_communication_vectorstore,
    init_cem_course_vectorstore,
    INDEX_DIR,
)
from app.memory import init_dynamodb
from app.conversations import init_conversations_table, get_shared_conversation
from app.ui.header import render_header, render_topbar, load_css
from app.ui.sidebar import render_sidebar
from app.ui.history import render_conversation_history
from app.ui.chat import render_history, render_chat
from app.ui.login import render_login
from app.ui.right_panel import render_right_panel

load_dotenv()

st.set_page_config(
    page_title="Agent IA Autonome",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================
# VUE PARTAGEE (lecture seule)
# ==========================

share_id = st.query_params.get("share")
if share_id:
    load_css("app/static/style.css")
    conv_table = init_conversations_table()
    shared_conv = get_shared_conversation(conv_table, share_id)

    if shared_conv:
        st.title(shared_conv.get("title", "Conversation partagée"))
        st.caption(
            f"Conversation partagée · lecture seule · "
            f"{shared_conv.get('created_at', '')[:10]}"
        )
        st.markdown("---")
        for msg in shared_conv.get("messages", []):
            with st.chat_message(msg.get("role", "user")):
                st.markdown(msg.get("content", ""))
    else:
        st.title("Conversation introuvable")
        st.error("Ce lien de partage n'est plus valide ou la conversation a été supprimée.")

    st.stop()

# ==========================
# LOGIN
# ==========================

load_css("app/static/style.css")
render_topbar()
render_login()

# ==========================
# SESSION STATE
# ==========================

if "memory" not in st.session_state:
    st.session_state.memory = MemorySaver()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "turn_count" not in st.session_state:
    st.session_state.turn_count = 0

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"streamlit-thread-{uuid.uuid4()}"

if "graphs" not in st.session_state:
    st.session_state.graphs = {}

if "sensor_data" not in st.session_state:
    st.session_state.sensor_data = {"df": None, "filename": None}

# ==========================
# AGENT + VECTORSTORE
# ==========================

if "vectorstore" not in st.session_state:
    vectorstore, embeddings = init_vectorstore()
    st.session_state.vectorstore = vectorstore
    st.session_state.embeddings = embeddings

if "communication_vectorstore" not in st.session_state:
    st.session_state.communication_vectorstore = init_communication_vectorstore()

if "cem_course_vectorstore" not in st.session_state:
    st.session_state.cem_course_vectorstore = init_cem_course_vectorstore()

if "agent" not in st.session_state:
    st.session_state.agent = create_agent(
        st.session_state.vectorstore,
        st.session_state.memory,
        st.session_state.sensor_data,
        st.session_state.communication_vectorstore,
        st.session_state.cem_course_vectorstore,
    )

agent, tools, llm = st.session_state.agent

# ==========================
# DYNAMODB
# ==========================

memory_table = init_dynamodb()
conv_table = init_conversations_table()
# L'email du compte connecte isole les conversations/preferences par
# utilisateur reel. render_login() garantit que user_email est present
# (st.stop() sinon) ; le fallback ne sert qu'a la vue partagee en lecture
# seule plus haut, qui s'arrete avant d'atteindre ce point.
USER_ID = st.session_state.get("user_email", os.getenv("USER_ID", "default_user"))

# ==========================
# UI
# ==========================

render_header()

# position:fixed (voir .right-panel dans style.css) -- ordre d'appel SANS
# effet sur le placement visuel, mais PAS sans effet sur la stabilite du
# DOM : appele ici, juste apres render_header() et AVANT render_chat(),
# ce bloc occupe toujours le meme index dans l'arbre d'elements de la
# zone principale, quel que soit le nombre de bulles/placeholders que
# render_chat() ajoute avant lui pendant un tour (chat_message user +
# chat_message assistant + ses 4 placeholders internes). Mesure via
# Playwright : appele APRES render_chat() (position precedente), ce
# decalage de position faisait disparaitre le noeud .right-panel du DOM
# -- pas seulement l'estomper comme pour .agent-header/.app-topbar --
# pendant toute la duree de agent.invoke() (bloquant, ~45s, voir
# commentaire AIBED-17 dans chat.py), Streamlit ne retrouvant plus de
# correspondance de position pour l'ancien rendu et le supprimant au lieu
# de le garder "stale" en attendant. Place ici (index stable), il reste
# monte et beneficie normalement de la regle opacity:1 ci-dessus dans
# style.css pendant l'attente.
render_right_panel(tools)

render_conversation_history(conv_table, USER_ID)
render_sidebar(
    memory_table, USER_ID, st.session_state.vectorstore, INDEX_DIR,
    st.session_state.sensor_data,
)

render_history()

config = {
    "configurable": {"thread_id": st.session_state.thread_id},
    "recursion_limit": 20,
}

render_chat(agent, config, conv_table=conv_table, user_id=USER_ID, llm=llm)

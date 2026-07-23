import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver

from app.agent import create_agent, init_vectorstore, INDEX_DIR
from app.memory import init_dynamodb
from app.conversations import init_conversations_table, get_shared_conversation
from app.ui.header import render_header, load_css
from app.ui.sidebar import render_sidebar
from app.ui.history import render_conversation_history
from app.ui.chat import render_history, render_chat
from app.ui.login import render_login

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

if "agent" not in st.session_state:
    st.session_state.agent = create_agent(
        st.session_state.vectorstore,
        st.session_state.memory,
        st.session_state.sensor_data,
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

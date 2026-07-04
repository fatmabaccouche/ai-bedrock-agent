import os
import re
import time

import streamlit as st
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver

from app.agent import create_agent, init_vectorstore, INDEX_DIR
from app.memory import init_dynamodb, save_user_memory, load_user_memory
from app.rag_uploader import render_pdf_uploader
from app.tools.python_tool import last_graph_b64

load_dotenv()

# ==========================
# INIT
# ==========================

st.set_page_config(page_title="Agent IA Autonome", page_icon="🤖")
st.title("🤖 Agent IA Autonome")
st.caption("AWS Bedrock + LangChain")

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
    st.session_state.thread_id = "streamlit-thread-0"

if "graphs" not in st.session_state:
    st.session_state.graphs = {}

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
    )

agent, tools = st.session_state.agent

# ==========================
# DYNAMODB
# ==========================

memory_table = init_dynamodb()
USER_ID = os.getenv("USER_ID", "default_user")

# ==========================
# HISTORIQUE
# ==========================

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if i in st.session_state.graphs:
            img_b64 = st.session_state.graphs[i]
            st.markdown(
                f'<img src="data:image/png;base64,{img_b64}" style="width:100%;"/>',
                unsafe_allow_html=True,
            )

# ==========================
# SIDEBAR
# ==========================

st.sidebar.title("Mémoire persistante")
st.sidebar.info(load_user_memory(memory_table, USER_ID))

pref = st.sidebar.text_input("Nouvelle préférence", key="preference_input")
if st.sidebar.button("Sauvegarder", key="save_preference_button"):
    st.sidebar.success(save_user_memory(memory_table, USER_ID, pref))

render_pdf_uploader(st.session_state.vectorstore, INDEX_DIR)

# ==========================
# CHAT
# ==========================

question = st.chat_input("Posez votre question...")

if question:

    st.session_state.turn_count += 1

    MAX_TURNS_PER_THREAD = 8
    if st.session_state.turn_count > MAX_TURNS_PER_THREAD:
        st.session_state.thread_id = f"streamlit-thread-{time.time()}"
        st.session_state.turn_count = 1

    config = {
        "configurable": {"thread_id": st.session_state.thread_id},
        "recursion_limit": 20,
    }

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        steps_expander = st.expander("🔍 Étapes de raisonnement", expanded=False)
        placeholder = st.empty()
        graph_slot = st.empty()
        response = ""

        # Réinitialiser le graphique
        import app.tools.python_tool as pt
        pt.last_graph_b64 = None

        for event in agent.stream(
            {"messages": [{"role": "user", "content": question}]},
            config=config,
            stream_mode="values",
        ):
            if "messages" not in event:
                continue

            message = event["messages"][-1]

            if not hasattr(message, "content"):
                continue

            tool_calls = getattr(message, "tool_calls", None)
            if tool_calls:
                for call in tool_calls:
                    steps_expander.markdown(
                        f"🛠️ **Appel outil** : `{call['name']}` "
                        f"avec arguments `{call['args']}`"
                    )

            if type(message).__name__ == "ToolMessage":
                tool_name = getattr(message, "name", "outil")
                steps_expander.markdown(
                    f"📥 **Résultat de `{tool_name}`** : {message.content}"
                )
                continue

            content = message.content
            if isinstance(content, str):
                response = content
            elif isinstance(content, list):
                response = "".join(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict)
                )
            else:
                response = str(content)

            response = re.sub(
                r"<thinking>.*?</thinking>", "", response, flags=re.DOTALL
            ).strip()

            if response:
                placeholder.markdown(response)

        # Afficher le graphique si généré
        if pt.last_graph_b64:
            graph_slot.markdown(
                f'<img src="data:image/png;base64,{pt.last_graph_b64}" style="width:100%; border-radius:8px;"/>',
                unsafe_allow_html=True,
            )
            msg_index = len(st.session_state.messages)
            st.session_state.graphs[msg_index] = pt.last_graph_b64

    st.session_state.messages.append({"role": "assistant", "content": response})

    MAX_MESSAGES = 20
    if len(st.session_state.messages) > MAX_MESSAGES:
        st.session_state.messages = st.session_state.messages[-MAX_MESSAGES:]
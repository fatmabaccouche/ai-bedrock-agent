import re
import streamlit as st
import app.tools.python_tool as pt


def render_history():
    """Affiche l'historique des messages."""
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if i in st.session_state.get("graphs", {}):
                img_b64 = st.session_state["graphs"][i]
                st.markdown(
                    f'<img src="data:image/png;base64,{img_b64}" '
                    f'style="width:100%; border-radius:12px; margin-top:8px;"/>',
                    unsafe_allow_html=True,
                )


def render_chat(agent, config: dict):
    """Affiche la zone de chat et gère les interactions."""

    question = st.chat_input("Posez votre question à l'agent...")

    if not question:
        return

    # Compteur de tours
    st.session_state.turn_count += 1

    MAX_TURNS_PER_THREAD = 8
    if st.session_state.turn_count > MAX_TURNS_PER_THREAD:
        import time
        st.session_state.thread_id = f"streamlit-thread-{time.time()}"
        st.session_state.turn_count = 1
        config["configurable"]["thread_id"] = st.session_state.thread_id

    # Ajouter message utilisateur
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        steps_expander = st.expander("🔍 Étapes de raisonnement", expanded=False)
        placeholder = st.empty()
        graph_slot = st.empty()
        response = ""

        # Réinitialiser le graphique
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

            # Appels d'outils
            tool_calls = getattr(message, "tool_calls", None)
            if tool_calls:
                for call in tool_calls:
                    steps_expander.markdown(
                        f"🛠️ **Appel outil** : `{call['name']}` "
                        f"avec arguments `{call['args']}`"
                    )

            # Résultats d'outils
            if type(message).__name__ == "ToolMessage":
                tool_name = getattr(message, "name", "outil")
                steps_expander.markdown(
                    f"📥 **Résultat de `{tool_name}`** : {message.content}"
                )
                continue

            # Réponse finale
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
                f'<img src="data:image/png;base64,{pt.last_graph_b64}" '
                f'style="width:100%; border-radius:12px; margin-top:8px;"/>',
                unsafe_allow_html=True,
            )
            msg_index = len(st.session_state.messages)
            st.session_state.graphs[msg_index] = pt.last_graph_b64

    # Sauvegarder la réponse
    st.session_state.messages.append({"role": "assistant", "content": response})

    MAX_MESSAGES = 20
    if len(st.session_state.messages) > MAX_MESSAGES:
        st.session_state.messages = st.session_state.messages[-MAX_MESSAGES:]
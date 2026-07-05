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

def detect_language(text: str) -> str:
    """Détecte la langue du texte."""
    arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
    if arabic_chars > 2:
        return "arabic"
    
    english_words = ["what", "how", "why", "when", "where", "who", 
                     "is", "are", "the", "a", "an", "tell", "give",
                     "show", "explain", "describe", "can", "could"]
    text_lower = text.lower()
    if any(word in text_lower.split() for word in english_words):
        return "english"
    
    return "french"


def inject_language_instruction(question: str) -> str:
    """Injecte l'instruction de langue dans la question."""
    lang = detect_language(question)
    
    if lang == "arabic":
        prefix = "أجب على هذا السؤال باللغة العربية فقط:\n"
    elif lang == "english":
        prefix = "Answer this question in English only:\n"
    else:
        prefix = "Réponds à cette question en français uniquement:\n"
    
    return prefix + question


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
        
        enriched_question = inject_language_instruction(question)

        for event, metadata in agent.stream(
            {"messages": [{"role": "user", "content": enriched_question}]},
            config=config,
            stream_mode="messages",
        ):
            # Appels d'outils
            if hasattr(event, "tool_calls") and event.tool_calls:
                for call in event.tool_calls:
                    steps_expander.markdown(
                        f"🛠️ **Appel outil** : `{call['name']}` "
                        f"avec arguments `{call['args']}`"
                    )

            # Résultats d'outils
            if type(event).__name__ == "ToolMessage":
                tool_name = getattr(event, "name", "outil")
                steps_expander.markdown(
                    f"📥 **Résultat de `{tool_name}`** : {event.content}"
                )
                continue

            # Streaming token par token
            if hasattr(event, "content"):
                content = event.content

                if isinstance(content, str) and content:
                    response += content
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict):
                            text = block.get("text", "")
                            if text:
                                response += text

                clean_response = re.sub(
                    r"<thinking>.*?</thinking>",
                    "",
                    response,
                    flags=re.DOTALL,
                ).strip()

                if clean_response:
                    placeholder.markdown(clean_response + "▌")

        # Enlever le curseur à la fin
        if response:
            clean_response = re.sub(
                r"<thinking>.*?</thinking>",
                "",
                response,
                flags=re.DOTALL,
            ).strip()
            placeholder.markdown(clean_response)
            response = clean_response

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
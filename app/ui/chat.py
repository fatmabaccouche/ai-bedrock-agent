import re
import time
import uuid
from html import escape
import streamlit as st
import app.tools.python_tool as pt
from app.conversations import (
    save_messages,
    update_title,
    generate_title,
    create_conversation,
)
from app.ui.icons import icon

SUGGESTED = [
    "What's the weather like in Tunis?",
    "Search the web for the latest AI news",
    "Trace la FFT d'un signal sinusoïdal 50Hz",
    "Characteristics of LM741 op-amp",
    "Design a Butterworth lowpass filter",
    "Quels sont les mécanismes de couplage électromagnétique ?",
]


CITATION_RE = re.compile(
    r"\(Source\s*:\s*([^,()]+?)(?:,\s*p\.?\s*([\d,\-\s]+))?\)",
    re.IGNORECASE,
)


def style_citations(text: str) -> str:
    """Transforme les citations '(Source: fichier.pdf, p.X)' en badges stylises."""
    escaped = escape(text)

    def repl(m):
        fname = m.group(1).strip()
        page = m.group(2).strip() if m.group(2) else None
        page_html = f'<span class="citation-page">p.{page}</span>' if page else ""
        return (
            f'<span class="citation-chip">'
            f'{icon("book_open", size=11, color="#005A9C")}'
            f'<span class="citation-file">{fname}</span>{page_html}'
            f'</span>'
        )

    return CITATION_RE.sub(repl, escaped)


ASSISTANT_AVATAR = "app/static/icons/robot.png"


def render_history():
    for i, msg in enumerate(st.session_state.messages):
        avatar = ASSISTANT_AVATAR if msg["role"] == "assistant" else None
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(style_citations(msg["content"]), unsafe_allow_html=True)
            if i in st.session_state.get("graphs", {}):
                img_b64 = st.session_state["graphs"][i]
                st.markdown(
                    f'<img src="data:image/png;base64,{img_b64}" '
                    f'style="width:100%; border-radius:12px; margin-top:8px;"/>',
                    unsafe_allow_html=True,
                )


def detect_language(text: str) -> str:
    if sum(1 for c in text if '\u0600' <= c <= '\u06FF') > 2:
        return "arabic"
    # "a" et "trace" retires : "a" collisionne avec la preposition
    # francaise "a" (accent souvent omis a la frappe), et "trace" est
    # exactement le verbe francais "tracer" a l'imperatif (utilise tel
    # quel dans les pastilles de suggestion, ex: "Trace la FFT ...").
    # Les deux faisaient basculer a tort des questions francaises en
    # detection anglaise.
    english = [
        "what", "how", "why", "when", "where", "who", "is", "are",
        "the", "an", "tell", "give", "show", "explain", "describe",
        "can", "could", "characteristics", "limits", "design",
    ]
    if any(w in text.lower().split() for w in english):
        return "english"
    return "french"


def inject_language_instruction(question: str) -> str:
    lang = detect_language(question)
    if lang == "arabic":
        return "أجب على هذا السؤال باللغة العربية فقط:\n" + question
    elif lang == "english":
        return "Answer this question in English only:\n" + question
    return "Réponds à cette question en français uniquement:\n" + question


def render_chat(agent, config: dict, conv_table=None, user_id: str = "default_user", llm=None):
    """Affiche la zone de chat avec sauvegarde des conversations."""

    clicked_question = None
    # Place le bloc d'accueil dans un placeholder pour pouvoir le retirer
    # immediatement si une question est soumise dans CE meme run : sinon
    # st.session_state.messages est encore vide au moment de ce test (il
    # n'est rempli qu'apres avoir lu question/clicked_question plus bas),
    # et le hero + les pastilles restaient affiches a cote de la 1ere
    # reponse au lieu de disparaitre.
    welcome_placeholder = st.empty()

    if not st.session_state.get("messages"):
        with welcome_placeholder.container():
            # Conteneur cle pour centrer verticalement le bloc d'accueil dans
            # l'espace disponible au-dessus du chat_input (voir .st-key-welcome_screen
            # dans style.css) sans toucher au positionnement du chat_input lui-meme.
            with st.container(key="welcome_screen"):
                st.markdown(
                    '<div class="welcome-hero">'
                    '<h2>How can I help you?</h2>'
                    '<p>Your autonomous AI agent, built on AWS Bedrock and LangGraph — '
                    'plus specialized tools for Electronics and Communication engineering.</p>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                with st.container(key="suggestion_row"):
                    rows = [SUGGESTED[i:i + 3] for i in range(0, len(SUGGESTED), 3)]
                    for row in rows:
                        cols = st.columns(len(row))
                        for col, q in zip(cols, row):
                            with col:
                                if st.button(q, key=f"sugg_{q}", use_container_width=True):
                                    clicked_question = q

    question = st.chat_input("Ask anything...") or clicked_question

    if not question:
        return

    welcome_placeholder.empty()

    # Afficher immediatement la question + l'indicateur de frappe, AVANT
    # tout appel reseau (DynamoDB), pour un premier retour visuel instantane.
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        steps = st.expander("Reasoning", expanded=False)
        placeholder = st.empty()
        graph_slot = st.empty()
        response = ""
        pt.last_graph_b64 = None

        placeholder.markdown(
            '<div class="thinking-dots"><span></span><span></span><span></span></div>',
            unsafe_allow_html=True,
        )

        # Bookkeeping conversation (DynamoDB) : fait apres l'affichage de
        # l'indicateur pour ne pas retarder le premier retour visuel.
        if conv_table and not st.session_state.get("current_conv"):
            thread_id = st.session_state.get("thread_id", f"thread-{time.time()}")
            conv = create_conversation(conv_table, user_id, thread_id)
            st.session_state.current_conv = conv

        st.session_state.turn_count += 1

        if st.session_state.turn_count > 8:
            new_thread = f"thread-{time.time()}"
            st.session_state.thread_id = new_thread
            st.session_state.turn_count = 1
            config["configurable"]["thread_id"] = new_thread

            if conv_table:
                conv = create_conversation(conv_table, user_id, new_thread)
                st.session_state.current_conv = conv

        enriched = inject_language_instruction(question)

        # On renvoie l'historique complet (deja borne a 20 messages plus bas)
        # a chaque tour plutot que de compter sur la persistance inter-tours
        # de MemorySaver. Deux raisons concretes observees :
        # 1. MemorySaver est en memoire, scope a la session Streamlit : apres
        #    un F5, une reconnexion ou le chargement d'une ancienne
        #    conversation depuis DynamoDB, le thread_id affiche n'a plus aucun
        #    checkpoint associe, meme si l'UI montre l'historique complet --
        #    l'agent "oubliait" tout le contexte precedent des la reprise.
        # 2. Si l'utilisateur change de conversation PENDANT un streaming
        #    (clic sur un autre thread dans la sidebar), le tour interrompu
        #    laisse un AIMessage avec tool_calls sans ToolMessage correspondant
        #    dans le checkpoint de ce thread -- toute reprise ulterieure sur ce
        #    meme thread_id echoue avec INVALID_CHAT_HISTORY. Utiliser un
        #    thread_id de checkpoint ephemere (un par appel) evite d'heriter
        #    d'un checkpoint corrompu par un tour precedent avorte.
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]
        history.append({"role": "user", "content": enriched})

        ephemeral_config = {
            **config,
            "configurable": {
                **config["configurable"],
                "thread_id": f"{config['configurable']['thread_id']}-turn-{uuid.uuid4()}",
            },
        }

        for event, metadata in agent.stream(
            {"messages": history},
            config=ephemeral_config,
            stream_mode="messages",
        ):
            if hasattr(event, "tool_calls") and event.tool_calls:
                for call in event.tool_calls:
                    steps.markdown(
                        f'<div class="tool-step">'
                        f'<span class="tool-step-badge">{icon("cpu", size=12, color="#FF8C00")}</span>'
                        f'<span class="tool-step-name">{escape(call["name"])}</span>'
                        f'<span class="tool-step-args">{escape(str(call["args"]))}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            if type(event).__name__ == "ToolMessage":
                steps.markdown(
                    f'<div class="tool-step tool-step-result">'
                    f'<span class="tool-step-badge">{icon("shield_check", size=12, color="#005A9C")}</span>'
                    f'<span class="tool-step-name">{escape(str(getattr(event, "name", "tool")))}</span>'
                    f'<span class="tool-step-args">{escape(str(event.content))}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                continue

            if hasattr(event, "content"):
                content = event.content
                if isinstance(content, str) and content:
                    response += content
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("text"):
                            response += block["text"]

                clean = re.sub(
                    r"<thinking>.*?</thinking>", "", response, flags=re.DOTALL
                ).strip()
                if clean:
                    placeholder.markdown(clean + "▌")

        if response:
            clean = re.sub(
                r"<thinking>.*?</thinking>", "", response, flags=re.DOTALL
            ).strip()
            placeholder.markdown(style_citations(clean), unsafe_allow_html=True)
            response = clean

        if pt.last_graph_b64:
            graph_slot.markdown(
                f'<img src="data:image/png;base64,{pt.last_graph_b64}" '
                f'style="width:100%; border-radius:12px; margin-top:12px;"/>',
                unsafe_allow_html=True,
            )
            st.session_state.graphs[len(st.session_state.messages)] = pt.last_graph_b64

    st.session_state.messages.append({"role": "assistant", "content": response})

    # Sauvegarder dans DynamoDB
    if conv_table:
        thread_id = st.session_state.get("thread_id")

        # Générer le titre après le premier échange
        is_first_message = len(st.session_state.messages) == 2
        if is_first_message and llm:
            title = generate_title(question, llm)
            update_title(conv_table, thread_id, title)
            if "current_conv" in st.session_state:
                st.session_state.current_conv["title"] = title

        # Sauvegarder les messages
        save_messages(conv_table, thread_id, st.session_state.messages)

    if len(st.session_state.messages) > 20:
        st.session_state.messages = st.session_state.messages[-20:]
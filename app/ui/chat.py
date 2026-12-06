import re
import time
import uuid
from html import escape
import streamlit as st
import streamlit.components.v1 as components
import app.tools.core.python_tool as pt
from app.auth import friendly_name_from_email
from app.conversations import (
    save_messages,
    update_title,
    generate_title,
    create_conversation,
)
from app.ui.icons import icon
from app.ui.chat_helpers import (
    ASSISTANT_AVATAR,
    style_citations,
    inject_language_instruction,
    extract_citations,
    build_activity_steps,
)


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
                # Salutation personnalisee (nom d'utilisateur du login) --
                # affichee uniquement si on l'a reellement, jamais inventee.
                # Garde-fou : si la valeur stockee ressemble encore a un
                # email brut (compte enregistre sans nom renseigne --
                # register_user retombe alors sur l'email complet), on en
                # derive un nom presentable plutot que de l'afficher tel
                # quel -- jamais l'email brut affiche comme salutation.
                raw_name = st.session_state.get("user_name", "").strip()
                if "@" in raw_name:
                    raw_name = friendly_name_from_email(raw_name)
                user_name = escape(raw_name)
                greeting_html = f'<p class="welcome-greeting">Hi, {user_name}</p>' if user_name else ""
                st.markdown(
                    '<div class="welcome-hero">'
                    f'{greeting_html}'
                    '<h2>How can I help you?</h2>'
                    '</div>',
                    unsafe_allow_html=True,
                )

                # Streamlit garde le conteneur de chat (stAppScrollToBottomContainer)
                # scrolle en bas de son contenu des le premier rendu -- comportement
                # natif du composant (nomme en consequence), pas une regression CSS
                # de ce pass de polish. Sur un ecran d'accueil plus haut que la
                # fenetre visible (petits ecrans/laptop, contenu accueil+cartes+
                # pastilles), ca laisse l'utilisateur face au bas de l'ecran (le
                # compositeur) au lieu du haut (salutation + cartes d'action) --
                # verifie via scrollHeight/scrollTop (ex: 400px de contenu hors
                # champ a 640px de large). Un simple reset ponctuel (quelques
                # setTimeout) ne suffit PAS : mesure via un releve repete du
                # scrollTop dans le temps, Streamlit re-declenche son propre
                # scroll-vers-le-bas plusieurs fois pendant l'hydratation
                # initiale (montage successif des icones/polices/composants),
                # d'ou ce "pin" actif (MutationObserver + poll) qui reimpose 0
                # tant que rien ne bouge, et se desactive tout seul des que
                # l'utilisateur scrolle volontairement (wheel/touch) ou apres
                # 3s. Remet le scroll en haut uniquement sur cet ecran
                # d'accueil (jamais pendant une conversation en cours, ou
                # "scroll vers le bas" est le comportement attendu pour voir
                # le dernier message). window.parent.document : le composant
                # s'execute dans un iframe Streamlit, meme origine que la
                # page principale.
                components.html(
                    """<script>
                    (function() {
                        try {
                            var doc = window.parent.document;
                            var el = doc.querySelector('[data-testid="stAppScrollToBottomContainer"]');
                            if (!el) { return; }
                            var userScrolled = false;
                            var stop = function() { userScrolled = true; };
                            el.addEventListener('wheel', stop, {passive: true});
                            el.addEventListener('touchmove', stop, {passive: true});
                            var pin = function() {
                                if (!userScrolled && el.scrollTop !== 0) { el.scrollTop = 0; }
                            };
                            pin();
                            var mo = new MutationObserver(pin);
                            mo.observe(el, {childList: true, subtree: true});
                            var poll = setInterval(pin, 100);
                            setTimeout(function() {
                                clearInterval(poll);
                                mo.disconnect();
                            }, 3000);
                        } catch (e) {}
                    })();
                    </script>""",
                    height=0,
                )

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
        # Placeholder cree AVANT l'expander "Reasoning" pour que le
        # checklist d'activite haut-niveau (rempli apres coup, une fois le
        # tour termine -- voir plus bas) s'affiche au-dessus du detail brut
        # repli par defaut, pas en dessous.
        activity_placeholder = st.empty()
        steps = st.expander("Reasoning", expanded=False)
        placeholder = st.empty()
        graph_slot = st.empty()
        response = ""
        tool_names_this_turn = []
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

        # Repli sans streaming (AIBED-17 regression, assumee explicitement) :
        # bedrock:InvokeModelWithResponseStream renvoie
        # "ValidationException: Operation not allowed" pour TOUT modele teste
        # sur ce compte (confirme identique pour amazon.nova-lite-v1:0 ET
        # us.anthropic.claude-haiku-4-5-20251001-v1:0 via un test isole
        # boto3 hors application) -- ce n'est donc pas specifique au modele,
        # ni un bug introduit par le changement Nova->Claude. bedrock:
        # InvokeModel (non-streaming) fonctionne normalement sur ce meme
        # compte. Restriction cote permissions du compte stagiaire, non
        # modifiable ici -- agent.invoke() remplace agent.stream(), la
        # reponse s'affiche donc d'un seul bloc plutot que token par token.
        result = agent.invoke({"messages": history}, config=ephemeral_config)
        new_messages = result["messages"][len(history):]

        for event in new_messages:
            if hasattr(event, "tool_calls") and event.tool_calls:
                for call in event.tool_calls:
                    tool_names_this_turn.append(call["name"])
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

        if response:
            clean = re.sub(
                r"<thinking>.*?</thinking>", "", response, flags=re.DOTALL
            ).strip()
            placeholder.markdown(style_citations(clean), unsafe_allow_html=True)
            response = clean

        # Checklist d'activite haut-niveau (pas de chain-of-thought, voir
        # build_activity_steps) + donnees pour le panneau de droite
        # (Agent Status / Useful Sources) -- rempli une seule fois, apres
        # coup, puisque agent.invoke() est bloquant (pas de streaming, voir
        # commentaire AIBED-17 plus haut) : aucune mise a jour live possible
        # pendant l'appel, seulement un etat "avant" (thinking-dots) et
        # "apres" (ce checklist).
        activity_steps = build_activity_steps(tool_names_this_turn)
        activity_html = "".join(
            f'<div class="activity-step">'
            f'{icon("check_circle", size=13, color="#16a34a")}'
            f'<span>{escape(s)}</span></div>'
            for s in activity_steps
        )
        activity_placeholder.markdown(
            f'<div class="activity-steps">{activity_html}</div>',
            unsafe_allow_html=True,
        )
        if tool_names_this_turn:
            st.session_state.last_tool_used = tool_names_this_turn[-1]
        st.session_state.last_tool_names = tool_names_this_turn
        st.session_state.last_sources = extract_citations(response)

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
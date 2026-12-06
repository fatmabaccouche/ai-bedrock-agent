from html import escape
import streamlit as st
from app.memory import save_user_memory, load_user_memory
from app.rag_uploader import render_pdf_uploader
from app.sensor_uploader import render_csv_uploader
from app.ui.icons import icon, icon_img
from app.ui.tools_meta import GENERAL_TOOLS


def _render_tool_row(icon_file, name, desc):
    # Ligne compacte statique (pas de bouton) : icone + nom + description +
    # fleche decorative, une seule chaine HTML sur une ligne (pas de ligne
    # vide + indentation -- voir la note dans right_panel.py sur le bug de
    # rendu Markdown/bloc de code preformatte).
    # BUG CORRIGE : cette fonction est appelee directement dans la boucle de
    # render_sidebar(), PAS a l'interieur d'un `with st.sidebar.xxx():` --
    # un st.markdown() "nu" ici rendait donc dans la zone de contenu
    # PRINCIPALE (contexte Streamlit par defaut), pas dans la sidebar,
    # meme si le titre de section juste au-dessus utilisait bien
    # st.sidebar.markdown(...). Repere via capture d'ecran reelle apres le
    # fix precedent (les lignes statiques apparaissaient en pleine largeur
    # sous "RESET CHAT" au lieu d'etre dans la sidebar) : st.sidebar.markdown
    # cible explicitement la sidebar, sans dependre d'un contexte "with"
    # actif au moment de l'appel.
    st.sidebar.markdown(
        f'<div class="tool-row"><div class="tool-row-icon">{icon_img(icon_file, size=22)}</div>'
        f'<div class="tool-row-text"><div class="tool-row-name">{escape(name)}</div>'
        f'<div class="tool-row-desc">{escape(desc)}</div></div>'
        f'<div class="tool-row-arrow">{icon("chevron_right", size=14, color="#c4cad3")}</div></div>',
        unsafe_allow_html=True,
    )


def _render_expandable_row(row_key: str, icon_html: str, name: str, desc: str, session_key: str):
    # Ligne interactive (RAG, Settings) : REUTILISE le meme balisage HTML
    # statique que les autres lignes (.tool-row, une seule chaine sans
    # st.columns) -- st.columns() applique nativement `flex-wrap: wrap` a
    # largeur etroite (verifie via getComputedStyle : flexWrap="wrap"), et
    # la colonne icone s'y retrouvait ecrasee a ~6px de haut pendant que
    # l'image continuait de deborder par-dessus le texte (bug reproduit a
    # 640px : "RAG"/l'icone se chevauchaient). Le vrai bouton Streamlit
    # (fleche expand/collapse) est superpose en position:absolute par-dessus
    # la fleche decorative du HTML (voir CSS) -- il ne participe plus au
    # flux flex de la ligne, donc immunise contre ce comportement natif.
    expanded = st.session_state.get(session_key, False)
    with st.sidebar.container(key=row_key):
        st.markdown(
            f'<div class="tool-row">'
            f'<div class="tool-row-icon">{icon_html}</div>'
            f'<div class="tool-row-text"><div class="tool-row-name">{escape(name)}</div>'
            f'<div class="tool-row-desc">{escape(desc)}</div></div>'
            f'<div class="tool-row-arrow">{icon("chevron_right", size=14, color="#c4cad3")}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        arrow_icon = ":material/expand_less:" if expanded else ":material/expand_more:"
        if st.button("", key=f"{row_key}_toggle", icon=arrow_icon):
            st.session_state[session_key] = not expanded
            st.rerun()
    return expanded


def _render_rag_row(vectorstore, INDEX_DIR: str):
    # La fleche revele/masque le widget d'upload PDF juste en dessous --
    # l'ajout de documents EST une action RAG.
    icon_file, name, desc = next(t for t in GENERAL_TOOLS if t[1] == "RAG")
    expanded = _render_expandable_row(
        "tool_row_rag", icon_img(icon_file, size=22), name, desc, "rag_row_expanded",
    )
    if expanded:
        with st.sidebar.container(key="tool_row_rag_extra"):
            render_pdf_uploader(vectorstore, INDEX_DIR)


def render_sidebar(memory_table, user_id: str, vectorstore, INDEX_DIR: str, sensor_data: dict = None):

    # "Tools" : liste compacte des 6 capacites reellement enregistrees sur
    # l'agent (GENERAL_TOOLS, voir tools_meta.py -- meme source de verite
    # que le resume "Tools" du panneau de droite).
    st.sidebar.markdown('<div class="sidebar-section-title">Tools</div>', unsafe_allow_html=True)
    for icon_file, name, desc in GENERAL_TOOLS:
        if name == "RAG":
            continue
        _render_tool_row(icon_file, name, desc)
    _render_rag_row(vectorstore, INDEX_DIR)

    # "Preferences" : ligne compacte "Settings" (fleche = vrai bouton,
    # meme mecanique que la ligne RAG ci-dessus) qui revele la preference
    # texte (AgentUserMemory sur DynamoDB, fonctionnalite reelle mais
    # jamais injectee dans le prompt a ce jour) ET l'upload CSV capteurs
    # (n'a pas de ligne dediee dans la liste des 6 ci-dessus).
    st.sidebar.markdown('<div class="sidebar-section-title">Preferences</div>', unsafe_allow_html=True)
    settings_expanded = _render_expandable_row(
        "tool_row_settings", icon("settings", size=20, color="#005A9C"),
        "Settings", "Preferences & data", "settings_row_expanded",
    )

    if settings_expanded:
        with st.sidebar.container(key="tool_row_settings_extra"):
            current_pref = load_user_memory(memory_table, user_id)
            if current_pref and current_pref != "Aucune préférence." and not current_pref.startswith("Erreur"):
                st.markdown(f"""
                <div class="resource-card">
                    <div class="resource-icon">{icon("star", size=18, color="#FF8C00")}</div>
                    <div>
                        <div class="resource-title">Saved</div>
                        <div class="resource-desc">{current_pref}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            pref = st.text_input(
                "preference",
                key="preference_input",
                placeholder="Your preference, e.g. respond in English",
                label_visibility="collapsed"
            )

            if st.button("Save", key="save_preference_button"):
                if pref.strip():
                    save_user_memory(memory_table, user_id, pref)
                    st.success("Saved.")
                else:
                    st.warning("Empty.")

            if sensor_data is not None:
                st.markdown('<div class="sidebar-subsection-title">Sensor data (CSV)</div>', unsafe_allow_html=True)
                render_csv_uploader(sensor_data)

    # Stats de session (turns/msgs/tools) retirees de l'UI -- turn_count
    # reste utilise ailleurs (rotation de thread apres 8 tours, voir
    # app/ui/chat.py) et n'est pas touche ici, seul l'affichage disparait.

    # Carte compte : meme identite visuelle (degrade bleu/orange pale) que
    # .app-topbar, mais sobre -- juste le nom/email et un avatar, pas
    # l'element principal de la sidebar.
    display_name = escape(st.session_state.get("user_name") or st.session_state.get("user_email", "Utilisateur"))
    user_email = escape(st.session_state.get("user_email", ""))
    st.sidebar.markdown(f"""
    <div class="account-card">
        <div class="account-card-avatar">{icon("user", size=16, color="#ffffff")}</div>
        <div class="account-card-info">
            <div class="account-card-name">{display_name}</div>
            <div class="account-card-email">{user_email}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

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
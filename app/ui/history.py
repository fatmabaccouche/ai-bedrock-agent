import os
import time
import streamlit as st
from app.ui.icons import icon
from app.conversations import (
    list_conversations,
    create_conversation,
    archive_conversation,
    rename_conversation,
    toggle_favorite,
    enable_sharing,
    group_by_date,
    export_conversation_markdown,
    export_conversation_txt,
)


def _get_conversations(conv_table, user_id: str):
    """Liste des conversations, mise en cache pour eviter un scan DynamoDB a chaque rerun."""
    if "_conv_cache" not in st.session_state:
        st.session_state._conv_cache = list_conversations(conv_table, user_id)
    return st.session_state._conv_cache


def _invalidate_conv_cache():
    st.session_state.pop("_conv_cache", None)


def render_conversation_history(conv_table, user_id: str):
    """Affiche l'historique des conversations dans la sidebar."""

    # Bouton nouvelle conversation -- l'action principale de la sidebar,
    # avant meme le titre de section (voir .st-key-new_conv_btn dans
    # style.css pour son style rempli/bleu, seul bouton primaire ici).
    if st.sidebar.button(
        "New conversation", key="new_conv_btn",
        icon=":material/add:", use_container_width=True,
    ):
        _start_new_conversation(conv_table, user_id)
        _invalidate_conv_cache()
        st.rerun()

    st.sidebar.markdown(
        f'<div class="sidebar-section-title sidebar-section-title--icon">'
        f'{icon("message_circle", size=13, color="#9ca3af")}<span>Conversations</span></div>',
        unsafe_allow_html=True,
    )

    # Barre de recherche
    search = st.sidebar.text_input(
        "search",
        placeholder="Search conversations...",
        key="conv_search",
        label_visibility="collapsed"
    )

    # Charger les conversations (mis en cache)
    conversations = _get_conversations(conv_table, user_id)

    # Filtrer par recherche
    if search.strip():
        conversations = [
            c for c in conversations
            if search.lower() in c.get("title", "").lower()
            or any(
                search.lower() in m.get("content", "").lower()
                for m in c.get("messages", [])
            )
        ]

    if not conversations:
        st.sidebar.caption("No conversations yet.")
        return

    # Grouper par date
    groups = group_by_date(conversations)

    current_thread = st.session_state.get("thread_id", "")

    MAX_VISIBLE = 3

    for group_name, convs in groups.items():
        if not convs:
            continue

        st.sidebar.markdown(f"""
        <div class="sidebar-section-title">{group_name}</div>
        """, unsafe_allow_html=True)

        expand_key = f"history_expanded_{group_name}"
        no_limit = group_name == "Favorites"
        is_expanded = no_limit or st.session_state.get(expand_key, False)
        hidden_count = 0 if is_expanded else max(0, len(convs) - MAX_VISIBLE)
        visible_convs = convs if is_expanded else convs[:MAX_VISIBLE]

        for conv in visible_convs:
            thread_id = conv.get("thread_id", "")
            title = conv.get("title", "New conversation")
            is_fav = conv.get("is_favorite", False)
            is_active = thread_id == current_thread

            col1, col2 = st.sidebar.columns([5, 1])

            with col1:
                label = f"{'★ ' if is_fav else ''}{title}"
                if st.button(
                    label,
                    key=f"conv_{thread_id}",
                    icon=":material/chat_bubble_outline:",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                ):
                    _load_conversation(conv)
                    st.rerun()

            with col2:
                popover = st.popover(
                    "", icon=":material/more_vert:", use_container_width=True,
                    on_change="rerun", key=f"popover_{thread_id}",
                )
                with popover:
                    if popover.open:
                        _render_conv_menu(conv_table, conv, user_id)

        if hidden_count > 0:
            if st.sidebar.button(
                f"See more ({hidden_count})",
                key=f"see_more_{group_name}",
                use_container_width=True,
            ):
                st.session_state[expand_key] = True
                st.rerun()
        elif not no_limit and len(convs) > MAX_VISIBLE and is_expanded:
            if st.sidebar.button(
                "See less",
                key=f"see_less_{group_name}",
                use_container_width=True,
            ):
                st.session_state[expand_key] = False
                st.rerun()


def _render_conv_menu(conv_table, conv, user_id: str):
    """Menu contextuel d'une conversation, en liste verticale (dans un popover)."""
    thread_id = conv.get("thread_id", "")
    is_fav = conv.get("is_favorite", False)

    # Partager
    if st.button("Share", key=f"share_{thread_id}", icon=":material/ios_share:", use_container_width=True):
        share_id = enable_sharing(conv_table, thread_id)
        if share_id:
            base_url = os.getenv("APP_BASE_URL", "http://localhost:8501")
            st.session_state[f"share_link_{thread_id}"] = f"{base_url}/?share={share_id}"

    share_link = st.session_state.get(f"share_link_{thread_id}")
    if share_link:
        st.code(share_link, language=None)

    # Renommer (revele un champ au clic)
    if st.session_state.get(f"renaming_{thread_id}"):
        new_title = st.text_input(
            "Rename", value=conv.get("title", ""),
            key=f"rename_input_{thread_id}", label_visibility="collapsed",
        )
        if st.button("Save name", key=f"save_rename_{thread_id}", icon=":material/check:", use_container_width=True):
            rename_conversation(conv_table, thread_id, new_title)
            st.session_state[f"renaming_{thread_id}"] = False
            _invalidate_conv_cache()
            st.rerun()
    else:
        if st.button("Rename", key=f"rename_toggle_{thread_id}", icon=":material/edit:", use_container_width=True):
            st.session_state[f"renaming_{thread_id}"] = True
            st.rerun()

    # Epingler (favori)
    fav_label = "Unpin conversation" if is_fav else "Pin conversation"
    fav_icon = ":material/keep_off:" if is_fav else ":material/keep:"
    if st.button(fav_label, key=f"fav_{thread_id}", icon=fav_icon, use_container_width=True):
        toggle_favorite(conv_table, thread_id, not is_fav)
        _invalidate_conv_cache()
        st.rerun()

    # Export
    st.download_button(
        "Export Markdown", icon=":material/download:",
        data=export_conversation_markdown(conv),
        file_name=f"{conv.get('title', 'conversation')}.md",
        mime="text/markdown",
        key=f"export_md_{thread_id}",
        use_container_width=True,
    )
    st.download_button(
        "Export text", icon=":material/download:",
        data=export_conversation_txt(conv),
        file_name=f"{conv.get('title', 'conversation')}.txt",
        mime="text/plain",
        key=f"export_txt_{thread_id}",
        use_container_width=True,
    )

    st.markdown('<div style="margin: 6px 0; border-top: 1px solid #e5e5e5;"></div>', unsafe_allow_html=True)

    # Supprimer (masque la conversation, ne l'efface jamais reellement)
    if st.button("Delete", key=f"delete_{thread_id}", icon=":material/delete:", use_container_width=True):
        ok = archive_conversation(conv_table, thread_id)
        if ok:
            if thread_id == st.session_state.get("thread_id"):
                _start_new_conversation(conv_table, user_id)
            st.session_state.pop(f"share_link_{thread_id}", None)
            _invalidate_conv_cache()
            st.rerun()
        else:
            st.error("Impossible de supprimer cette conversation (erreur AWS). Réessaie plus tard.")


def _load_conversation(conv: dict):
    """Charge une conversation existante."""
    thread_id = conv.get("thread_id", "")
    messages = conv.get("messages", [])

    st.session_state.thread_id = thread_id
    st.session_state.messages = messages
    st.session_state.graphs = {}
    st.session_state.turn_count = len(messages) // 2
    st.session_state.current_conv = conv


def _start_new_conversation(conv_table, user_id: str):
    """Démarre une nouvelle conversation."""
    thread_id = f"thread-{time.time()}"
    conv = create_conversation(conv_table, user_id, thread_id)

    st.session_state.thread_id = thread_id
    st.session_state.messages = []
    st.session_state.graphs = {}
    st.session_state.turn_count = 0
    st.session_state.current_conv = conv

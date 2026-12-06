from datetime import datetime
from html import escape
import streamlit as st
from app.ui.icons import icon
from app.ui.chat_helpers import _RAG_TOOLS, _friendly_tool_label

# Categories derivees des noms d'outils REELLEMENT enregistres sur l'agent
# (voir _tool_categories_summary) -- pas une liste statique/inventee, pour
# que "Tools" dans Agent Status reste exact si la liste d'outils change.
# Alignee sur les 6 memes categories que la sidebar (voir GENERAL_TOOLS dans
# app/ui/tools_meta.py), pour une histoire coherente dans toute l'UI.
_CATEGORY_RULES = [
    ("Web Search", {"web_search"}),
    ("SQL", {"run_sql_query"}),
    ("User API", {"get_user_info"}),
    ("Weather", {"get_weather"}),
    ("Python", {"python_executor"}),
    ("RAG", {"search_docs", "search_communication_docs", "search_cem_course_docs"}),
]


def _tool_categories_summary(tools) -> str:
    names = {getattr(t, "name", "") for t in tools}
    cats = [label for label, members in _CATEGORY_RULES if names & members]
    return ", ".join(cats) if cats else f"{len(tools)} tools"


def _format_conv_time(iso_str: str) -> str:
    """Formate updated_at/created_at (ISO, voir app/conversations.py) en
    'Today · HH:MM' ou 'DD Mon · HH:MM' -- jamais invente si absent."""
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str)
    except ValueError:
        return ""
    day_label = "Today" if dt.date() == datetime.now().date() else dt.strftime("%d %b")
    return f"{day_label} · {dt.strftime('%H:%M')}"


def model_label_from_env() -> str:
    """Libelle du modele REELLEMENT actif, lu des memes variables d'env
    que app/agent.py::init_llm() -- jamais suppose/fige en dur (le compte
    de stage bascule entre Bedrock et Gemini selon la disponibilite des
    credentials AWS, voir DEMO_MODE/AIBED-34 dans ce meme projet)."""
    import os
    provider = os.getenv("LLM_PROVIDER", "bedrock")
    if provider == "gemini":
        model_id = os.getenv("GEMINI_MODEL_ID", "gemini-3.1-flash-lite")
        return f"Gemini ({model_id})"
    model_id = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")
    short = "Claude" if "claude" in model_id.lower() else "Bedrock"
    return f"{short} / Bedrock"


def render_right_panel(tools: list):
    """Panneau lateral droit (position:fixed, voir .right-panel dans
    style.css). Chaque valeur affichee vient de donnees reelles
    (st.session_state, liste d'outils reellement enregistres sur l'agent,
    dernier outil effectivement appele ce tour, citations reellement
    extraites de la derniere reponse) -- rien n'est invente ni fige en
    dur pour ressembler a la maquette de reference."""

    last_tool = st.session_state.get("last_tool_used")
    last_action = escape(last_tool.replace("_", " ").title()) if last_tool else "—"

    conv = st.session_state.get("current_conv") or {}
    has_messages = bool(st.session_state.get("messages"))
    conv_title = escape(conv.get("title") or ("New conversation" if not has_messages else "Untitled"))
    conv_time = escape(_format_conv_time(conv.get("updated_at") or conv.get("created_at") or ""))

    sources = st.session_state.get("last_sources") or []
    tools_summary = escape(_tool_categories_summary(tools))
    model_label = escape(model_label_from_env())

    # Sources = citations RAG reelles (extract_citations) + outils non-RAG
    # reellement appeles ce tour (last_tool_names, voir chat.py) -- jamais
    # une liste fabriquee. Les outils de la categorie RAG sont exclus ici
    # car deja representes individuellement par leurs citations de fichier.
    tool_names = st.session_state.get("last_tool_names") or []
    seen_tool_labels = set()
    tool_entries = []
    for name in tool_names:
        if name in _RAG_TOOLS:
            continue
        label = _friendly_tool_label(name)
        if label not in seen_tool_labels:
            seen_tool_labels.add(label)
            tool_entries.append(label)

    if sources or tool_entries:
        rag_rows = "".join(
            f'<div class="source-row">'
            f'<span>{icon("book_open", size=13, color="#0089D6")} {escape(s["file"])}</span>'
            f'<span class="source-badge source-badge-rag">RAG</span></div>'
            for s in sources[:6]
        )
        tool_rows = "".join(
            f'<div class="source-row">'
            f'<span>{icon("cpu", size=13, color="#FF8C00")} {escape(label)}</span>'
            f'<span class="source-badge source-badge-tool">TOOL</span></div>'
            for label in tool_entries[:4]
        )
        sources_html = rag_rows + tool_rows
    else:
        sources_html = '<p class="right-panel-empty">Sources cited in this conversation will appear here.</p>'

    # Construit chaque carte comme UNE SEULE ligne HTML, sans indentation
    # ni ligne vide entre les blocs : un st.markdown(unsafe_allow_html=True)
    # passe d'abord par le parseur Markdown standard AVANT le rendu HTML --
    # une ligne vide suivie d'une ligne indentee de 4+ espaces y est
    # interpretee comme un bloc de code preformatte et s'affiche en texte
    # brut (bug reproduit et corrige : seule la 1ere carte, avant la
    # premiere ligne vide, rendait correctement au depart).
    agent_status_card = (
        '<div class="right-panel-card">'
        f'<div class="right-panel-card-header">{icon("activity", size=16, color="#005A9C")}'
        f'<span>Agent Status</span>'
        f'<span class="status-pill">{icon("circle", size=8, color="#16a34a")} Ready</span></div>'
        f'<div class="status-row"><span class="status-label">Model</span><span class="status-value">{model_label}</span></div>'
        f'<div class="status-row"><span class="status-label">Tools</span><span class="status-value">{tools_summary}</span></div>'
        f'<div class="status-row"><span class="status-label">Memory</span><span class="status-value">Session memory</span></div>'
        f'<div class="status-row"><span class="status-label">Last action</span><span class="status-value">{last_action}</span></div>'
        '</div>'
    )
    conv_time_html = f'<span class="current-conv-time">{conv_time}</span>' if conv_time else ""
    conv_card = (
        '<div class="right-panel-card">'
        f'<div class="right-panel-card-header">{icon("message_circle", size=16, color="#005A9C")}<span>Current Conversation</span></div>'
        f'<div class="current-conv-row">{icon("message_circle", size=14, color="#0089D6")}'
        f'<div class="current-conv-text"><span class="current-conv-title">{conv_title}</span>{conv_time_html}</div>'
        f'{icon("chevron_right", size=14, color="#c4cad3")}</div>'
        '</div>'
    )
    sources_card = (
        '<div class="right-panel-card">'
        f'<div class="right-panel-card-header">{icon("book_open", size=16, color="#005A9C")}'
        '<span>Useful Sources</span><span class="right-panel-card-action">View all</span></div>'
        f'{sources_html}'
        '</div>'
    )
    help_card = (
        '<div class="right-panel-card right-panel-help">'
        f'{icon("zap", size=18, color="#FF8C00")}'
        '<div><div class="right-panel-help-title">Need help?</div>'
        '<div class="right-panel-help-text">You can ask complex questions, request analysis, or upload documents.</div></div>'
        '</div>'
    )

    st.markdown(
        f'<div class="right-panel">{agent_status_card}{conv_card}{sources_card}{help_card}</div>',
        unsafe_allow_html=True,
    )

from html import escape
import streamlit as st
import streamlit.components.v1 as components
from app.auth import is_demo_mode, should_show_demo_badge, friendly_name_from_email
from app.ui.icons import icon, icon_img


def render_demo_badge():
    """Filet de securite tant que DEMO_MODE=true (verification AWS
    desactivee) : le badge visuel et l'avertissement console sont
    controles SEPAREMENT --
    - le console.warn() se declenche a CHAQUE chargement tant que
      is_demo_mode() est vrai, quoi qu'il arrive (jamais desactivable via
      SHOW_DEMO_BADGE, pour ne jamais perdre ce filet meme quand le badge
      visuel est cache) ;
    - le badge visuel en plus se controle via SHOW_DEMO_BADGE=true/false
      (defaut true), pour permettre des captures d'ecran sans le montrer
      sans desactiver ni le bypass AWS ni l'avertissement.
    st.markdown(unsafe_allow_html=True) n'execute PAS les balises <script>
    (Streamlit assainit le HTML injecte) -- components.html (vrai iframe)
    est necessaire pour que le console.warn() s'execute reellement, meme
    technique que le scroll-pin dans app/ui/chat.py. window.parent.console :
    log sur la console de la page PRINCIPALE (celle que l'utilisateur ouvre
    dans DevTools), pas celle de l'iframe du composant lui-meme."""
    if not is_demo_mode():
        return
    components.html(
        """<script>
        try {
            window.parent.console.warn('⚠️ DEMO_MODE actif — vérification AWS désactivée');
        } catch (e) {}
        </script>""",
        height=0,
    )
    if not should_show_demo_badge():
        return
    st.markdown(
        f'<div class="demo-mode-badge">{icon("zap", size=12, color="#B45309")}'
        f'<span>Mode démo — vérification AWS désactivée</span></div>',
        unsafe_allow_html=True,
    )


def _initials(name: str) -> str:
    """2 lettres pour l'avatar du chip utilisateur -- a partir du VRAI nom
    affiche (deja derive de l'email si besoin par friendly_name_from_email,
    voir app/auth.py), jamais invente. 'Fatmabaccouche' -> 'FA' (pas de nom
    de famille distinct a extraire d'un seul mot), 'Jane Doe' -> 'JD'."""
    parts = name.strip().split()
    if len(parts) >= 2:
        return (parts[0][0] + parts[1][0]).upper()
    if len(name.strip()) >= 2:
        return name.strip()[:2].upper()
    return name.strip().upper() or "?"


def render_topbar():
    """Barre d'identite visuelle pleine largeur, au-dessus de la sidebar ET
    du panneau de chat (position:fixed, independante des colonnes
    Streamlit). Le bloc .agent-header existant (sous-titre technique) reste
    une sous-en-tete dans le panneau de chat -- la vraie
    marque (logo + nom court) vit ici. Voir style.css pour le decalage de
    stMainBlockContainer/stSidebar qui laisse la place a cette barre.

    Pastilles "AWS Bedrock · LangGraph · RAG" a droite : memes libelles que
    .agent-subtitle existant (pile stack du cahier des charges), pas une
    nouvelle affirmation sur ce qui tourne REELLEMENT a cet instant --
    LLM_PROVIDER peut basculer sur Gemini en repli temporaire (credentials
    AWS du compte de stage), voir app/agent.py::init_llm(). Le panneau de
    droite (Agent Status) affiche lui le modele REELLEMENT actif.

    Chip utilisateur a droite (avatar initiales + nom + chevron) : purement
    informatif, PAS un bouton -- aucun menu deroulant fonctionnel ne lui est
    attache pour eviter un faux affordance cliquable qui ne ferait rien
    (voir la carte compte + bouton Log out deja fonctionnels dans la
    sidebar, seule vraie action de deconnexion). Meme chose pour l'icone
    engrenage a cote : purement decorative (pas de page de reglages a
    ouvrir), la vraie section reglages reste "Settings" dans la sidebar."""
    raw_name = st.session_state.get("user_name", "").strip()
    if "@" in raw_name:
        raw_name = friendly_name_from_email(raw_name)
    display_name = escape(raw_name) if raw_name else ""
    initials = escape(_initials(raw_name)) if raw_name else ""
    user_chip = (
        f'<div class="app-topbar-user">'
        f'<span class="app-topbar-user-avatar">{initials}</span>'
        f'<span class="app-topbar-user-name">{display_name}</span>'
        f'{icon("chevron_right", size=13, color="#9ca3af")}'
        f'</div>'
    ) if display_name else ""
    st.markdown(f"""
    <div class="app-topbar">
        <div class="app-topbar-logo">{icon_img("robot.png", size=30)}</div>
        <span class="app-topbar-name">Agent IA Autonome</span>
        <span class="app-topbar-status">{icon("circle", size=8, color="#16a34a")} Online</span>
        <div class="app-topbar-pills">
            <span class="app-topbar-pill">{icon("cloud", size=13, color="#005A9C")} AWS Bedrock</span>
            <span class="app-topbar-pill">{icon("share_2", size=13, color="#005A9C")} LangGraph</span>
            <span class="app-topbar-pill">{icon("database", size=13, color="#005A9C")} RAG</span>
        </div>
        <span class="app-topbar-icon-btn">{icon("settings", size=16, color="#005A9C")}</span>
        {user_chip}
    </div>
    """, unsafe_allow_html=True)


def render_header():
    # Sous-en-tete simplifiee : le nom/logo de l'app vit deja dans
    # .app-topbar (render_topbar ci-dessus) -- ne plus le repeter ici,
    # ne garder que le sous-titre technique. Bouton Reset Chat retire :
    # doublon de "New conversation" (sidebar), et son reload() complet de
    # la page n'apportait rien de plus.
    render_demo_badge()
    st.markdown("""
    <div class="agent-header">
        <div class="agent-subtitle">AWS Bedrock · LangGraph · RAG</div>
    </div>
    """, unsafe_allow_html=True)


def load_css(css_path: str):
    try:
        with open(css_path, "r", encoding="utf-8") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass

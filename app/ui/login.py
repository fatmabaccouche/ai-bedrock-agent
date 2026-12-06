import streamlit as st
from app.ui.icons import icon
from app.auth import login_user, register_user
from app.memory import init_dynamodb
from app.ui.header import render_demo_badge


def is_authenticated() -> bool:
    return st.session_state.get("authenticated", False)


def _render_header(title: str, subtitle: str):
    st.markdown(
        """
        <div class="login-wrap">
            <div class="login-card">
                <div class="login-icon">%s</div>
                <h2>%s</h2>
                <p>%s</p>
            </div>
        </div>
        """ % (icon("lock", size=28, color="#005A9C"), title, subtitle),
        unsafe_allow_html=True,
    )


def _render_login_form(table):
    with st.form("login_form", clear_on_submit=False):
        email = st.text_input(
            "Email",
            key="login_email",
            placeholder="Email",
            label_visibility="collapsed",
        )
        password = st.text_input(
            "Mot de passe",
            type="password",
            key="login_password",
            placeholder="Mot de passe",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Se connecter", use_container_width=True)

    if submitted:
        success, result = login_user(table, email, password)
        if success:
            st.session_state.authenticated = True
            st.session_state.user_email = email.strip().lower()
            st.session_state.user_name = result
            st.rerun()
        else:
            st.error(result)

    with st.container(key="auth_switch_link"):
        if st.button("Pas encore de compte ? Créer un compte", use_container_width=True):
            st.session_state.auth_mode = "register"
            st.rerun()


def _render_register_form(table):
    with st.form("register_form", clear_on_submit=False):
        name = st.text_input(
            "Nom",
            key="register_name",
            placeholder="Nom",
            label_visibility="collapsed",
        )
        email = st.text_input(
            "Email",
            key="register_email",
            placeholder="Email",
            label_visibility="collapsed",
        )
        password = st.text_input(
            "Mot de passe",
            type="password",
            key="register_password",
            placeholder="Mot de passe (6 caractères min.)",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Créer un compte", use_container_width=True)

    if submitted:
        success, message = register_user(table, email, password, name)
        if success:
            # Pas de st.rerun() ici : on reste sur l'ecran d'inscription pour
            # que le message de succes reste visible, l'utilisateur clique
            # ensuite lui-meme sur le lien de connexion ci-dessous.
            st.success(f"{message} Vous pouvez maintenant vous connecter.")
        else:
            st.error(message)

    with st.container(key="auth_switch_link"):
        if st.button("Déjà un compte ? Se connecter", use_container_width=True):
            st.session_state.auth_mode = "login"
            st.rerun()


def render_login():
    """Affiche le formulaire de connexion/inscription et arrete le script si non authentifie."""
    if is_authenticated():
        return

    if "auth_mode" not in st.session_state:
        st.session_state.auth_mode = "login"

    table = init_dynamodb()

    render_demo_badge()
    _, col, _ = st.columns([1, 1, 1])
    with col:
        if st.session_state.auth_mode == "register":
            _render_header("Créer un compte", "Rejoignez l'agent IA autonome")
            _render_register_form(table)
        else:
            _render_header("Agent IA Autonome", "Connecte-toi pour continuer")
            _render_login_form(table)

    st.stop()

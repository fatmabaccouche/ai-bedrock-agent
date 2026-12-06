import hashlib
import logging
import os
import re
import secrets
from datetime import datetime


def is_demo_mode() -> bool:
    """Mode demo LOCAL TEMPORAIRE (captures d'ecran) : DEMO_MODE=true dans
    .env UNIQUEMENT -- absent de task-definition.json / config de
    deploiement. NE JAMAIS activer en dehors d'une machine locale de dev :
    quand actif, login_user() n'effectue plus aucune verification reelle."""
    return os.getenv("DEMO_MODE", "false").strip().lower() == "true"


def should_show_demo_badge() -> bool:
    """Controle UNIQUEMENT l'affichage VISUEL du badge "Mode demo" a
    l'ecran -- separe de is_demo_mode(), qui reste la seule source de
    verite pour le contournement AWS reel (jamais desactive par cette
    variable). SHOW_DEMO_BADGE=false masque juste le badge (ex: pour des
    captures d'ecran) sans toucher au bypass ni a l'avertissement console
    (voir render_demo_badge dans app/ui/header.py). Par defaut true si
    absente, pour ne rien casser ailleurs."""
    return os.getenv("SHOW_DEMO_BADGE", "true").strip().lower() == "true"


def friendly_name_from_email(email: str) -> str:
    """Derive un nom de repli presentable a partir d'un email : garde
    uniquement la partie du nom local AVANT le premier point ou chiffre,
    en Title Case (ex: 'fatmabaccouche017@gmail.com' -> 'Fatmabaccouche',
    'fatma.baccouche@ex.com' -> 'Fatma'). Utilise quand aucun vrai nom
    n'est disponible (mode demo, ou compte sans nom renseigne) -- jamais
    l'email brut affiche tel quel en majuscules."""
    local = email.split("@")[0]
    match = re.match(r"^[^.\d]+", local)
    return match.group(0).capitalize() if match else "Utilisateur"


def hash_password(password: str, salt: str = None) -> tuple:
    """Hash un mot de passe avec PBKDF2-SHA256. Genere un salt si absent."""
    if salt is None:
        salt = secrets.token_hex(16)
    pwd_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), salt.encode(), 100_000
    ).hex()
    return pwd_hash, salt


def register_user(table, email: str, password: str, name: str) -> tuple:
    """Cree un compte dans la table AgentUserMemory (user_id = email).

    Retourne (succes: bool, message: str).
    """
    email = email.strip().lower()
    name = name.strip()

    if not email or "@" not in email:
        return False, "Adresse email invalide."
    if not password or len(password) < 6:
        return False, "Le mot de passe doit contenir au moins 6 caracteres."

    try:
        existing = table.get_item(Key={"user_id": email})
        if existing.get("Item", {}).get("password_hash"):
            return False, "Un compte existe deja avec cet email."

        pwd_hash, salt = hash_password(password)
        table.put_item(
            Item={
                "user_id": email,
                "name": name or email,
                "password_hash": pwd_hash,
                "salt": salt,
                "created_at": datetime.now().isoformat(),
            }
        )
        return True, "Compte cree avec succes."
    except Exception as e:
        # Meme traitement que login_user : detail technique dans les logs
        # serveur uniquement, jamais dans le message renvoye a l'UI.
        logging.error(f"Erreur DynamoDB lors de la creation du compte ({email}) : {e}")
        return False, "Erreur de connexion, réessaie plus tard."


def login_user(table, email: str, password: str) -> tuple:
    """Verifie les identifiants. Retourne (succes: bool, nom_ou_erreur: str)."""
    email = email.strip().lower()

    if is_demo_mode():
        # BYPASS TEMPORAIRE (captures d'ecran locales, DynamoDB indisponible) :
        # aucune verification reelle, connecte avec n'importe quel
        # email/mdp. Ne touche pas a register_user ni au chemin normal
        # ci-dessous, qui restent intacts et actifs des que DEMO_MODE est
        # absent/false.
        logging.warning(f"DEMO_MODE actif : login sans verification AWS pour '{email}'.")
        return True, friendly_name_from_email(email)

    try:
        response = table.get_item(Key={"user_id": email})
        item = response.get("Item")
        if not item or "password_hash" not in item:
            return False, "Email ou mot de passe incorrect."

        pwd_hash, _ = hash_password(password, item.get("salt"))
        if not secrets.compare_digest(pwd_hash, item["password_hash"]):
            return False, "Email ou mot de passe incorrect."

        return True, item.get("name", email)
    except Exception as e:
        # Le detail technique (ex: identifiants AWS invalides/expires) va
        # dans les logs serveur uniquement -- jamais dans le message
        # renvoye a l'UI, qui pourrait exposer des details d'infrastructure
        # a l'utilisateur final.
        logging.error(f"Erreur DynamoDB lors du login ({email}) : {e}")
        return False, "Erreur de connexion, réessaie plus tard."

import hashlib
import secrets
from datetime import datetime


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
        return False, f"Erreur lors de la creation du compte : {e}"


def login_user(table, email: str, password: str) -> tuple:
    """Verifie les identifiants. Retourne (succes: bool, nom_ou_erreur: str)."""
    email = email.strip().lower()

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
        return False, f"Erreur de connexion : {e}"

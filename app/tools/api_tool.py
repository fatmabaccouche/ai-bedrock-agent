import requests
from pydantic import BaseModel, Field
from langchain_core.tools import tool


class UserInfoInput(BaseModel):
    user_id: str = Field(
        description="Identifiant numérique de l'utilisateur, entre 1 et 10."
    )


@tool(args_schema=UserInfoInput)
def get_user_info(user_id: str) -> str:
    """Récupère les informations d'un utilisateur à partir de son ID numérique."""

    if not user_id.strip().isdigit():
        return (
            "ERREUR DE FORMAT : user_id doit être un nombre entre 1 et 10 "
            "(ex: '3'). Corrige et réessaie."
        )

    url = f"https://jsonplaceholder.typicode.com/users/{user_id}"

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        return (
            f"Nom : {data['name']}\n"
            f"Email : {data['email']}\n"
            f"Ville : {data['address']['city']}\n"
            f"Entreprise : {data['company']['name']}"
        )
    except Exception as e:
        return f"ERREUR API : utilisateur introuvable ou erreur réseau ({e}). Vérifie l'ID."
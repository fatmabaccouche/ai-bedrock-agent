import os
import sqlite3
import requests
from dotenv import load_dotenv

from langchain_aws import ChatBedrock
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

#initialiser le modèle
llm = ChatBedrock(
    model_id="amazon.nova-lite-v1:0",
    credentials_profile_name=os.getenv("AWS_PROFILE"),
    region_name=os.getenv("AWS_REGION"),
    model_kwargs={
        "maxTokens": 500,
        "temperature": 0.2
    }
)

#Création des outils
@tool

@tool
def web_search(query: str) -> str:
    """Utilise cet outil pour rechercher des informations récentes sur Internet."""
    print("===== WEB SEARCH APPELÉ =====")
    print("Requête :", query)

    try:
        results = list(DDGS().text(query, max_results=3))

        if not results:
            return "Aucun résultat trouvé."

        summary = ""
        for r in results:
            summary += (
                f"Titre : {r.get('title', 'Sans titre')}\n"
                f"Résumé : {r.get('body', 'Pas de résumé')}\n"
                f"Lien : {r.get('href', '')}\n\n"
            )

        return summary

    except Exception as e:
        return f"Erreur recherche web : {repr(e)}"

def get_user_info(user_id: str) -> str:
    """Utilise cet outil pour récupérer les informations d’un utilisateur depuis une API REST."""
    url = f"https://jsonplaceholder.typicode.com/users/{user_id}"

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()

        return (
            f"Nom : {data.get('name')}\n"
            f"Email : {data.get('email')}\n"
            f"Ville : {data.get('address', {}).get('city')}\n"
            f"Entreprise : {data.get('company', {}).get('name')}"
        )
    except Exception as e:
        return f"Erreur API : {e}"

@tool
def run_sql_query(query: str) -> str:
    """Utilise cet outil pour exécuter uniquement des requêtes SQL SELECT sur la base company.db."""
    if not query.strip().lower().startswith("select"):
        return "Erreur : seules les requêtes SELECT sont autorisées."

    try:
        connection = sqlite3.connect("database/company.db")

        cursor = connection.cursor()
        cursor.execute(query)
        rows = cursor.fetchall()
        connection.close()

        if not rows:
            return "Aucun résultat trouvé."

        return str(rows)

    except Exception as e:
        return f"Erreur SQL : {e}"

system_prompt = """
Tu es un agent IA autonome.
Tu peux utiliser les outils disponibles si nécessaire.

Règles :
- Utilise les outils uniquement quand c’est utile.
- Ne répète pas le même appel outil plusieurs fois.
- Après maximum quelques essais, donne une réponse finale claire.
- Pour la base SQL, utilise uniquement des requêtes SELECT.
"""

#permettre à l’agent de se souvenir des messages précédents dans la même conversation.
memory = MemorySaver()

#agent ReAct
#combiner le modèle AWS Bedrock avec les deux outils

agent = create_react_agent(
    model=llm,
    tools=[get_user_info, run_sql_query, web_search],
    prompt=system_prompt,
    checkpointer=st.session_state.memory
)

config = {
    "configurable": {"thread_id": "conversation_test"}, #identifie la conversation pour conserver la mémoire
    "recursion_limit": 8 #limite le nombre d’étapes afin d’éviter les boucles infinies
}

print("\n--- Question 1 : API REST ---")
response1 = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Donne-moi les informations de l'utilisateur numéro 1."
            }
        ]
    },
    config=config
)

print(response1["messages"][-1].content)

print("\n--- Question 2 : Mémoire ---")
response2 = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Dans quelle ville habite-t-il ?"
            }
        ]
    },
    config=config
)

print(response2["messages"][-1].content)

print("\n--- Question 3 : SQL ---")
response3 = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Quel est le salaire de Fatma dans la base de données ?"
            }
        ]
    },
    config=config
)

print(response3["messages"][-1].content)
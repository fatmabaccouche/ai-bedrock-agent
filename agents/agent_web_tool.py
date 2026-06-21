import os
from dotenv import load_dotenv

from langchain_aws import ChatBedrock
from langchain.agents import create_agent
from langchain_core.tools import Tool

from ddgs import DDGS

load_dotenv()

llm = ChatBedrock(
    model_id="amazon.nova-lite-v1:0",
    credentials_profile_name=os.getenv("AWS_PROFILE"),
    region_name=os.getenv("AWS_REGION"),
    model_kwargs={
        "maxTokens": 500,
        "temperature": 0.2
    }
)

def web_search(query: str) -> str:
    print("===== WEB SEARCH APPELÉ =====")
    print("Requête :", query)

    try:
        results = DDGS().text(query, max_results=3)
        results = list(results)

        if not results:
            return "Aucun résultat trouvé."

        summary = ""

        for r in results:
            title = r.get("title", "Sans titre")
            body = r.get("body", "Pas de résumé")
            href = r.get("href", "")

            summary += (
                f"Titre : {title}\n"
                f"Résumé : {body}\n"
                f"Lien : {href}\n\n"
            )

        return summary

    except Exception as e:
        return f"Erreur recherche web : {repr(e)}"

search_tool = Tool(
    name="web_search",
    func=web_search,
    description=(
        "Utilise obligatoirement cet outil pour toute question récente, "
        "actualité, météo, président actuel, prix actuel, versions de logiciels, "
        "ou informations susceptibles de changer."
    )
)

system_prompt = """
Tu es un agent IA avec accès à un outil de recherche Web.

Règle obligatoire :
Si la question concerne une information actuelle, récente ou susceptible de changer,
tu dois utiliser l'outil web_search avant de répondre.

Exemples :
- président actuel
- météo actuelle
- dernière version d'un logiciel
- prix actuel
- actualités
"""

agent = create_agent(
    model=llm,
    tools=[search_tool],
    system_prompt=system_prompt
)

response = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "Qui est le président actuel de la France ?"
        }
    ]
})

print(response["messages"][-1].content)
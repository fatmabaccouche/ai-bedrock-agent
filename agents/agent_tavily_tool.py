import os
from dotenv import load_dotenv

from tavily import TavilyClient
from langchain_core.tools import Tool
from langchain_aws import ChatBedrock
from langchain.agents import create_agent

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

client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

def tavily_search(query: str) -> str:
    try:
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=3
        )

        results = response.get("results", [])

        if not results:
            return "Aucun résultat trouvé."

        summary = ""
        for r in results:
            summary += (
                f"Titre : {r.get('title', 'Sans titre')}\n"
                f"Résumé : {r.get('content', 'Pas de résumé')}\n"
                f"Lien : {r.get('url', '')}\n\n"
            )

        return summary

    except Exception as e:
        return f"Erreur Tavily : {e}"

tavily_tool = Tool(
    name="tavily_search",
    func=tavily_search,
    description="Utilise cet outil pour rechercher des informations récentes sur Internet avec Tavily."
)

agent = create_agent(
    model=llm,
    tools=[tavily_tool]
)

print(tavily_search("latest stable Python version"))
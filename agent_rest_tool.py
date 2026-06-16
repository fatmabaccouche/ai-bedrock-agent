import os
import requests
from dotenv import load_dotenv

from langchain_core.tools import Tool
from langchain_aws import ChatBedrock
from langchain.agents import create_agent

load_dotenv()

llm = ChatBedrock(
    model_id="amazon.nova-lite-v1:0",
    credentials_profile_name=os.getenv("AWS_PROFILE"),
    region_name=os.getenv("AWS_REGION"),
    model_kwargs={
        "maxTokens": 300,
        "temperature": 0.2
    }
)

def get_user_info(user_id: str) -> str:
    url = f"https://jsonplaceholder.typicode.com/users/{user_id}"

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        data = response.json()

        name = data.get("name", "Inconnu")
        email = data.get("email", "Inconnu")
        city = data.get("address", {}).get("city", "Inconnue")
        company = data.get("company", {}).get("name", "Inconnue")

        return (
            f"Nom : {name}\n"
            f"Email : {email}\n"
            f"Ville : {city}\n"
            f"Entreprise : {company}"
        )

    except Exception as e:
        return f"Erreur API : {e}"

api_tool = Tool(
    name="get_user_info",
    func=get_user_info,
    description="Utilise cet outil pour obtenir les informations d’un utilisateur à partir de son identifiant numérique."
)

agent = create_agent(
    model=llm,
    tools=[api_tool]
)

response = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "Donne-moi les informations de l'utilisateur numéro 1."
        }
    ]
})

print(response["messages"][-1].content)
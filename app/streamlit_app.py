import os
import re
import time
import sqlite3
import requests
import streamlit as st
import boto3

from datetime import datetime
from dotenv import load_dotenv
from ddgs import DDGS
from tavily import TavilyClient

from langchain_aws import ChatBedrock
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver


# =========================
# Chargement configuration
# =========================
load_dotenv()

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


# =========================
# Interface Streamlit
# =========================
st.set_page_config(page_title="Agent IA Autonome", page_icon="🤖")
st.title("🤖 Agent IA Autonome")
st.caption("AWS Bedrock + LangChain + Tools")


# =========================
# Modèle AWS Bedrock
# =========================
llm = ChatBedrock(
    model_id=os.getenv("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0"),
    credentials_profile_name=os.getenv("AWS_PROFILE"),
    region_name=os.getenv("AWS_BEDROCK_REGION"),
    model_kwargs={
        "maxTokens": 400,
        "temperature": 0.2
    }
)


# =========================
# DynamoDB mémoire persistante
# =========================
session = boto3.Session(
    profile_name=os.getenv("AWS_PROFILE"),
    region_name=os.getenv("AWS_DYNAMODB_REGION")
)

dynamodb = session.resource("dynamodb")
memory_table = dynamodb.Table(os.getenv("DYNAMODB_TABLE"))
USER_ID = os.getenv("USER_ID", "default_user")


def save_user_memory(preference: str) -> str:
    try:
        memory_table.put_item(
            Item={
                "user_id": USER_ID,
                "preference": preference,
                "updated_at": datetime.now().isoformat()
            }
        )
        return "Préférence sauvegardée avec succès."
    except Exception as e:
        return f"Erreur sauvegarde DynamoDB : {e}"


def load_user_memory() -> str:
    try:
        response = memory_table.get_item(Key={"user_id": USER_ID})
        item = response.get("Item")

        if not item:
            return "Aucune préférence sauvegardée."

        return item.get("preference", "Aucune préférence sauvegardée.")

    except Exception as e:
        return f"Erreur lecture DynamoDB : {e}"


# =========================
# Outil API REST utilisateur
# =========================
@tool
def get_user_info(user_id: str) -> str:
    """
    Utilise cet outil uniquement pour récupérer les informations d’un utilisateur externe
    à partir de son identifiant numérique.
    Exemple : utilisateur numéro 1.
    """
    print("===== API REST APPELÉE =====")
    print("User ID :", user_id)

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
        return f"Erreur API : {e}. Ne pas inventer de réponse."


# =========================
# Outil SQL
# =========================
@tool
def run_sql_query(query: str) -> str:
    """
    Utilise cet outil pour répondre aux questions concernant les employés,
    les salaires, les départements, les rôles et les données internes stockées
    dans la base SQLite company.db.
    La requête doit obligatoirement être une requête SQL SELECT.
    """
    print("===== SQL TOOL APPELÉ =====")
    print("Requête SQL :", query)

    if not query.strip().lower().startswith("select"):
        return "Erreur : seules les requêtes SELECT sont autorisées. Ne pas inventer de réponse."

    try:
        connection = sqlite3.connect("database/company.db")
        cursor = connection.cursor()
        cursor.execute(query)
        rows = cursor.fetchall()
        connection.close()

        if not rows:
            return "Aucun résultat trouvé dans la base de données. Ne pas inventer de réponse."

        return str(rows)

    except Exception as e:
        return f"Erreur SQL : {e}. Ne pas inventer de réponse."


# =========================
# Outil Web Search avec Retry + Fallback
# =========================
@tool
def web_search(query: str) -> str:
    """
    Utilise cet outil pour rechercher des informations récentes sur Internet.
    En cas d'erreur avec DuckDuckGo, l'outil retente puis utilise Tavily comme solution alternative.
    """
    print("===== WEB SEARCH APPELÉ =====")
    print("Requête Web :", query)

    for attempt in range(1, 4):
        try:
            print(f"Tentative DuckDuckGo {attempt}/3")

            results = list(DDGS().text(query, max_results=3))

            if results:
                summary = "Résultats via DuckDuckGo :\n\n"

                for r in results:
                    summary += (
                        f"Titre : {r.get('title', 'Sans titre')}\n"
                        f"Résumé : {r.get('body', 'Pas de résumé')}\n"
                        f"Lien : {r.get('href', '')}\n\n"
                    )

                return summary

        except Exception as e:
            print(f"Erreur DuckDuckGo tentative {attempt} :", e)
            time.sleep(1)

    try:
        print("DuckDuckGo a échoué. Passage à Tavily...")

        response = tavily_client.search(
            query=query,
            search_depth="basic",
            max_results=3
        )

        results = response.get("results", [])

        if results:
            summary = "Résultats via Tavily :\n\n"

            for r in results:
                summary += (
                    f"Titre : {r.get('title', 'Sans titre')}\n"
                    f"Résumé : {r.get('content', 'Pas de résumé')}\n"
                    f"Lien : {r.get('url', '')}\n\n"
                )

            return summary

        return "Aucun résultat trouvé avec DuckDuckGo ni Tavily. Ne pas inventer de réponse."

    except Exception as e:
        return f"Erreur recherche web après retry et fallback : {e}. Ne pas inventer de réponse."


# =========================
# Outil météo Open-Meteo
# =========================
@tool
def get_weather(city: str) -> str:
    """
    Utilise cet outil pour obtenir la météo actuelle d'une ville.
    Exemples : Tunis, Paris, Sfax, Londres.
    """
    print("===== WEATHER API APPELÉE =====")
    print("Ville :", city)

    coordinates = {
        "tunis": (36.8065, 10.1815),
        "sfax": (34.7406, 10.7603),
        "sousse": (35.8256, 10.6369),
        "paris": (48.8566, 2.3522),
        "london": (51.5074, -0.1278),
        "rome": (41.9028, 12.4964),
        "new york": (40.7128, -74.0060)
    }

    city_lower = city.lower().strip()

    if city_lower not in coordinates:
        return f"Ville '{city}' non disponible dans l'outil météo. Ne pas inventer de réponse."

    latitude, longitude = coordinates[city_lower]

    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={latitude}&longitude={longitude}"
        f"&current=temperature_2m,relative_humidity_2m,wind_speed_10m"
    )

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        data = response.json()["current"]

        return (
            f"Météo actuelle à {city.title()} :\n"
            f"🌡 Température : {data['temperature_2m']} °C\n"
            f"💧 Humidité : {data['relative_humidity_2m']} %\n"
            f"💨 Vent : {data['wind_speed_10m']} km/h"
        )

    except Exception as e:
        return f"Erreur météo : {e}. Ne pas inventer de réponse."


# =========================
# Prompt anti-hallucination
# =========================
system_prompt = """
Tu es un agent IA autonome disposant de quatre outils :
- get_user_info : API REST utilisateur
- run_sql_query : base de données SQLite
- web_search : recherche Web
- get_weather : API météo Open-Meteo

Tu dois respecter STRICTEMENT les règles suivantes :

1. N'invente jamais une information.
2. Si une information nécessite un outil, tu dois obligatoirement utiliser cet outil.
3. Utilise uniquement les informations réellement retournées par les outils.
4. Si un outil retourne une erreur, aucun résultat, ou contient “Ne pas inventer de réponse”, tu dois dire clairement que l'information est indisponible.
5. N'essaie jamais de compléter, deviner ou supposer une réponse.
6. Ne dis jamais qu'une information est vraie si elle n'a pas été fournie par un outil ou par la conversation.
7. Ne mélange pas les résultats de plusieurs outils sans raison.

Règles d'utilisation des outils :

• Questions sur les employés, salaires, départements ou rôles :
→ utilise obligatoirement run_sql_query.

• Questions concernant un utilisateur externe identifié par un numéro :
→ utilise obligatoirement get_user_info.

• Questions sur la météo actuelle, température, humidité ou vent :
→ utilise obligatoirement get_weather.

• Questions concernant les actualités, un président actuel, un prix actuel,
une version de logiciel, un événement récent ou toute information susceptible d'évoluer :
→ utilise obligatoirement web_search.

Contraintes SQL :
- Utilise uniquement des requêtes SELECT.
- Ne génère jamais de requête UPDATE, INSERT, DELETE ou DROP.

Contraintes de réponse :
- Réponds clairement et simplement.
- Si l’outil ne donne pas de résultat, réponds : “Je ne dispose pas de cette information dans les données disponibles.”
- Ne montre pas les balises <thinking> dans la réponse finale.
- Après avoir obtenu les résultats des outils, rédige une réponse fidèle aux informations obtenues.
"""


# =========================
# Mémoire court terme
# =========================
if "memory" not in st.session_state:
    st.session_state.memory = MemorySaver()

if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================
# Création agent ReAct
# =========================
agent = create_react_agent(
    model=llm,
    tools=[
        get_user_info,
        run_sql_query,
        web_search,
        get_weather
    ],
    prompt=system_prompt,
    checkpointer=st.session_state.memory
)

config = {
    "configurable": {"thread_id": "streamlit_conversation"},
    "recursion_limit": 20
}


# =========================
# Affichage historique
# =========================
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# =========================
# Sidebar mémoire persistante
# =========================
st.sidebar.header("Mémoire persistante")

saved_memory = load_user_memory()
st.sidebar.write("Préférence sauvegardée :")
st.sidebar.info(saved_memory)

new_preference = st.sidebar.text_input("Ajouter / modifier une préférence")

if st.sidebar.button("Sauvegarder la préférence"):
    result = save_user_memory(new_preference)
    st.sidebar.success(result)

# =========================
# Chat utilisateur
# =========================
user_input = st.chat_input("Posez votre question...")

if user_input:

    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):

        placeholder = st.empty()
        final_answer = ""

        for event in agent.stream(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": user_input
                    }
                ]
            },
            config=config,
            stream_mode="values"
        ):
            

            if "messages" not in event:
                continue

            last_message = event["messages"][-1]

            if not hasattr(last_message, "content"):
                continue

            content = last_message.content

            if isinstance(content, str):
                final_answer = content

            elif isinstance(content, list):
                final_answer = "".join(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict)
                )

            else:
                final_answer = str(content)

            final_answer = re.sub(
                r"<thinking>.*?</thinking>",
                "",
                final_answer,
                flags=re.DOTALL
            ).strip()

            placeholder.markdown(final_answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": final_answer
            }
        )
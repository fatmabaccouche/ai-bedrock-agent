import os
import sqlite3
import requests
import streamlit as st
from dotenv import load_dotenv
from ddgs import DDGS

from langchain_aws import ChatBedrock
from langchain_core.tools import tool 
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

import time
from tavily import TavilyClient

import boto3
from datetime import datetime


load_dotenv() #Chargement des variables d'environnement
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY")) #Création du client Tavily

#Interface Streamlit
st.set_page_config(page_title="Agent IA Autonome", page_icon="🤖")
st.title(" Agent IA Autonome")
st.caption("AWS Bedrock + LangChain + Tools")

#Création du modèle IA
llm = ChatBedrock(
    model_id="amazon.nova-lite-v1:0",
    credentials_profile_name=os.getenv("AWS_PROFILE"),
    region_name=os.getenv("AWS_BEDROCK_REGION"),
    model_kwargs={
        "maxTokens": 400,
        "temperature": 0.2
    }
)

#Connexion DynamoDB 
session = boto3.Session(
    profile_name=os.getenv("AWS_PROFILE"),
    region_name=os.getenv("AWS_DYNAMODB_REGION")
)

dynamodb = session.resource("dynamodb")

memory_table = dynamodb.Table(os.getenv("DYNAMODB_TABLE"))
USER_ID = os.getenv("USER_ID", "default_user")

#sauvegarder une préférence utilisateur
def save_user_memory(preference: str) -> str:
    try:

        #sauvegarder la préférence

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

#lire la préférence enregistrée dans DynamoDB 
def load_user_memory() -> str:
    try:
        response = memory_table.get_item(
            Key={"user_id": USER_ID}
        )
        item = response.get("Item")

        if not item:
            return "Aucune préférence sauvegardée."

        return item.get("preference", "Aucune préférence sauvegardée.")

    except Exception as e:
        return f"Erreur lecture DynamoDB : {e}"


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
        return f"Erreur API : {e}"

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

@tool
def web_search(query: str) -> str:
    """
    Utilise cet outil pour rechercher des informations récentes sur Internet :
    actualités, météo, président actuel, versions de logiciels, prix actuels,
    événements sportifs ou toute information susceptible de changer.
    """
    print("===== WEB SEARCH APPELÉ =====")
    print("Requête Web :", query)

    try:
        results = list(DDGS().text(query, max_results=3))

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

@tool
def web_search(query: str) -> str:
    """
    Utilise cet outil pour rechercher des informations récentes sur Internet.
    En cas d'erreur avec DuckDuckGo, l'outil retente puis utilise Tavily comme solution alternative.
    """
    print("===== WEB SEARCH APPELÉ =====")
    print("Requête Web :", query)

    # 1) Première stratégie : DuckDuckGo avec retry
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

    # 2) Stratégie alternative : Tavily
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

        return "Aucun résultat trouvé avec DuckDuckGo ni Tavily."

    except Exception as e:
        return f"Erreur recherche web après retry et fallback : {e}"
    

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
        return f"Ville '{city}' non disponible."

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
        return f"Erreur météo : {e}"
    

system_prompt = """
Tu es un agent IA autonome connecté à trois outils : API REST, SQL et Web Search.

Règles obligatoires :
- Pour une information actuelle, récente ou susceptible de changer, utilise web_search.
- Pour une question sur un président actuel, météo, prix actuel, version de logiciel ou actualité, utilise web_search.
- Pour une question sur les employés, salaires, départements ou rôles, utilise run_sql_query.
- Pour une question sur un utilisateur externe avec un numéro, utilise get_user_info.
- Pour SQL, utilise uniquement des requêtes SELECT.
- Ne répète pas le même outil plusieurs fois inutilement.
- Après quelques essais, donne une réponse finale claire.
- Pour toute question concernant la météo ou la température actuelle d'une ville, utilise obligatoirement get_weather.
"""

if "memory" not in st.session_state:
    st.session_state.memory = MemorySaver()

if "messages" not in st.session_state:
    st.session_state.messages = []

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
    "recursion_limit": 6
}

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

st.sidebar.header("Mémoire persistante")

saved_memory = load_user_memory()
st.sidebar.write("Préférence sauvegardée :")
st.sidebar.info(saved_memory)

new_preference = st.sidebar.text_input("Ajouter / modifier une préférence")

if st.sidebar.button("Sauvegarder la préférence"):
    result = save_user_memory(new_preference)
    st.sidebar.success(result)

user_input = st.chat_input("Posez votre question...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("L'agent réfléchit..."):
            response = agent.invoke(
                {
                    "messages": [
                        {"role": "user", "content": user_input}
                    ]
                },
                config=config
            )

            final_answer = response["messages"][-1].content
            import re

            final_answer = re.sub(
            r"<thinking>.*?</thinking>",
            "",
            final_answer,
            flags=re.DOTALL
            ).strip()
            
        with st.expander("Étapes intermédiaires / outils utilisés"):
            for msg in response["messages"]:
                st.write(msg)

        st.markdown(final_answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": final_answer}
    )
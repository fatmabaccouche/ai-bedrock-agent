import os
import re
import io
import time
import sqlite3
import contextlib
from datetime import datetime
from pydantic import BaseModel, Field
import boto3
import requests
import streamlit as st

from dotenv import load_dotenv
from ddgs import DDGS
from tavily import TavilyClient

from langchain_aws import ChatBedrock
from langchain_core.tools import tool

from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langchain_aws import BedrockEmbeddings
from langchain_community.vectorstores import FAISS
# ==========================
# CACHE SIMPLE (TTL en mémoire)
# ==========================

CACHE_TTL_SECONDS = 600  # 10 minutes

_tool_cache = {}

def get_from_cache(key: str):
    entry = _tool_cache.get(key)
    if not entry:
        return None
    value, timestamp = entry
    if time.time() - timestamp > CACHE_TTL_SECONDS:
        del _tool_cache[key]
        return None
    return value

def set_in_cache(key: str, value: str):
    _tool_cache[key] = (value, time.time())




# ==========================
# INDEX RAG (FAISS)
# ==========================

bedrock_client = boto3.client(
    service_name="bedrock-runtime",
    region_name=os.getenv("AWS_BEDROCK_REGION", "us-east-1"),
)

embeddings = BedrockEmbeddings(
    client=bedrock_client,
    model_id="amazon.titan-embed-text-v1",
)

INDEX_DIR = "faiss_index"

if os.path.exists(INDEX_DIR):
    vectorstore = FAISS.load_local(
        INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print("===== INDEX FAISS CHARGE =====")
else:
    vectorstore = None
    print("===== INDEX FAISS INTROUVABLE =====")

# ==========================
# Chargement configuration
# ==========================

load_dotenv()

tavily_client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

# ==========================
# Interface Streamlit
# ==========================

st.set_page_config(
    page_title="Agent IA Autonome",
    page_icon="🤖"
)

st.title("🤖 Agent IA Autonome")
st.caption("AWS Bedrock + LangChain")

# ==========================
# Modèle Bedrock
# ==========================

llm = ChatBedrock(
    model_id=os.getenv(
        "BEDROCK_MODEL_ID",
        "amazon.nova-lite-v1:0"
    ),
    credentials_profile_name=os.getenv("AWS_PROFILE"),
    region_name=os.getenv("AWS_BEDROCK_REGION"),
    model_kwargs={
        "maxTokens": 400,
        "temperature": 0.2,
    },
)

# ==========================
# DynamoDB
# ==========================

session = boto3.Session(
    profile_name=os.getenv("AWS_PROFILE"),
    region_name=os.getenv("AWS_DYNAMODB_REGION"),
)

dynamodb = session.resource("dynamodb")

memory_table = dynamodb.Table(
    os.getenv("DYNAMODB_TABLE")
)

USER_ID = os.getenv(
    "USER_ID",
    "default_user"
)

# ==========================
# Sauvegarde mémoire
# ==========================

def save_user_memory(preference: str) -> str:
    try:
        memory_table.put_item(
            Item={
                "user_id": USER_ID,
                "preference": preference,
                "updated_at": datetime.now().isoformat(),
            }
        )
        return "Préférence sauvegardée."
    except Exception as e:
        return f"Erreur DynamoDB : {e}"


def load_user_memory():
    try:
        response = memory_table.get_item(
            Key={"user_id": USER_ID}
        )

        item = response.get("Item")

        if not item:
            return "Aucune préférence."

        return item["preference"]

    except Exception as e:
        return f"Erreur lecture : {e}"

class SearchDocsInput(BaseModel):
    query: str = Field(
        description="Question technique précise pour rechercher dans la documentation (datasheets, normes CEM, télécoms). Ex: 'tension nominale condensateur MKP', 'limites émissions CISPR 22'."
    )


# ==========================
# SCHEMAS PYDANTIC
# ==========================

class UserInfoInput(BaseModel):
    user_id: str = Field(...)

class SQLQueryInput(BaseModel):
    query: str = Field(...)

class WebSearchInput(BaseModel):
    query: str = Field(...)

class WeatherInput(BaseModel):
    city: str = Field(...)

class PythonExecutorInput(BaseModel):
    code: str = Field(...)


# ==========================
# API REST
# ==========================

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
    
# ==========================
# SQL
# ==========================

@tool(args_schema=SQLQueryInput)
def run_sql_query(query: str) -> str:
    """Exécute uniquement des requêtes SQL SELECT."""

    if not query.strip().lower().startswith("select"):
        return "Erreur : seules les requêtes SELECT sont autorisées."

    try:
        conn = sqlite3.connect("database/company.db")
        cur = conn.cursor()

        cur.execute(query)
        rows = cur.fetchall()

        conn.close()

        if not rows:
            return "Aucun résultat."

        return str(rows)

    except Exception as e:
        return( f"Erreur SQL : {e}. "
        "Vérifie le nom des tables/colonnes et corrige la syntaxe avant de réessayer."
        )
    

# ==========================
# WEB SEARCH
# ==========================

@tool(args_schema=WebSearchInput)
def web_search(query: str) -> str:
    """Recherche Web avec DuckDuckGo puis Tavily."""

    if not query.strip():
        return (
            "ERREUR DE FORMAT : la requête de recherche est vide. "
            "Fournis des termes de recherche concis (3 à 8 mots)."
        )

    cache_key = f"search:{query.lower().strip()}"
    cached = get_from_cache(cache_key)
    if cached:
        print(f"===== CACHE HIT : {cache_key} =====")
        return cached

    try:
        results = list(
            DDGS().text(
                query,
                max_results=3
            )
        )

        if results:
            text = ""
            for r in results:
                text += (
                    f"Titre : {r.get('title')}\n"
                    f"Résumé : {r.get('body')}\n"
                    f"Lien : {r.get('href')}\n\n"
                )
            result = text[:1500]
            set_in_cache(cache_key, result)
            return result

    except Exception:
        pass

    try:
        response = tavily_client.search(
            query=query,
            max_results=3,
            search_depth="basic"
        )

        text = ""
        for r in response["results"]:
            text += (
                f"Titre : {r['title']}\n"
                f"Résumé : {r['content']}\n"
                f"Lien : {r['url']}\n\n"
            )
        result = text[:1500]
        set_in_cache(cache_key, result)
        return result

    except Exception as e:
        return (
            f"ERREUR RECHERCHE : {e}. "
            "Reformule la requête avec des termes plus simples et réessaie."
        )



# ==========================
# METEO
# ==========================

@tool(args_schema=WeatherInput)
def get_weather(city: str) -> str:
    """Retourne la météo actuelle."""

    villes = {
        "tunis": (36.8065, 10.1815),
        "sfax": (34.7406, 10.7603),
        "sousse": (35.8256, 10.6369),
        "paris": (48.8566, 2.3522),
        "london": (51.5074, -0.1278),
        "rome": (41.9028, 12.4964),
        "new york": (40.7128, -74.0060),
    }

    city = city.lower().strip()

    if city not in villes:
        return (
            f"ERREUR DE FORMAT : ville '{city}' inconnue. "
            f"Utilise uniquement une de ces villes : {', '.join(villes.keys())}."
        )

    cache_key = f"weather:{city}"
    cached = get_from_cache(cache_key)
    if cached:
        print(f"===== CACHE HIT : {cache_key} =====")
        return cached

    lat, lon = villes[city]

    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}"
        f"&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,wind_speed_10m"
    )

    try:
        data = requests.get(url, timeout=10).json()["current"]

        result = (
            f"Température : {data['temperature_2m']} °C\n"
            f"Humidité : {data['relative_humidity_2m']} %\n"
            f"Vent : {data['wind_speed_10m']} km/h"
        )

        set_in_cache(cache_key, result)
        return result

    except Exception as e:
        return f"ERREUR MÉTÉO : {e}. Réessaie dans quelques instants."
    


# ==========================
# PYTHON EXECUTOR
# ==========================

python_globals = {
    "__builtins__": {
        "print": print,
        "range": range,
        "len": len,
        "sum": sum,
        "min": min,
        "max": max,
        "sorted": sorted,
        "enumerate": enumerate,
        "abs": abs,
        "int": int,
        "float": float,
        "str": str,
        "list": list,
        "dict": dict,
        "set": set,
        "tuple": tuple,
    }
}

@tool(args_schema=PythonExecutorInput)
def python_executor(code: str) -> str:
    """
    Génère et exécute du code Python de manière sécurisée dans un environnement sandbox.
    Le résultat final DOIT être assigné à une variable nommée 'result'.
    """
    global python_globals

    if "result" not in code:
        return (
            "ERREUR DE FORMAT : ton code ne contient pas de variable 'result'. "
            "Réécris le code en assignant le résultat final à une variable nommée 'result'."
        )

    output = io.StringIO()

    try:
        python_globals.pop("result", None)

        with contextlib.redirect_stdout(output):
            exec(code, python_globals, python_globals)

        if "result" in python_globals:
            return str(python_globals["result"])

        printed = output.getvalue().strip()
        if printed:
            return printed

        return "Code Python exécuté avec succès, mais aucune variable 'result' trouvée."

    except Exception as e:
        return (
            f"ERREUR D'EXÉCUTION PYTHON : {e}. "
            "Corrige la syntaxe ou la logique du code et réessaie."
        )


# ==========================
# RAG - SEARCH DOCS
# ==========================

@tool(args_schema=SearchDocsInput)
def search_docs(query: str) -> str:
    """
    Recherche dans la documentation technique indexée :
    datasheets de composants électroniques (condensateurs MKP, LM741,
    NE555, LM158), normes CEM (EN 55032, CISPR 22), et télécoms (4G LTE).
    Utilise cet outil pour toute question technique sur ces documents.
    """

    if vectorstore is None:
        return (
            "ERREUR : l'index documentaire n'est pas disponible. "
            "Lancez d'abord app/index_docs.py pour indexer les documents."
        )

    if not query.strip():
        return "ERREUR DE FORMAT : la requête est vide."

    try:
        # Recherche des 4 chunks les plus pertinents
        docs = vectorstore.similarity_search(query, k=4)

        if not docs:
            return "Aucun document pertinent trouvé pour cette question."

        result = ""
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "inconnu")
            page = doc.metadata.get("page", "?")
            filename = os.path.basename(source)
            result += (
                f"[Source {i} : {filename}, page {page}]\n"
                f"{doc.page_content}\n\n"
            )

        return result[:2000]

    except Exception as e:
        return f"ERREUR RAG : {e}."
    

# ==========================
# PROMPT SYSTEM
# ==========================

system_prompt = """
Tu es un agent IA autonome utilisant LangGraph, avec accès à des outils précis.

OUTILS DISPONIBLES :
- get_user_info(user_id) : récupère les infos d'un utilisateur (id numérique 1 à 10)
- run_sql_query(query) : exécute une requête SQL SELECT en lecture seule
- web_search(query) : recherche web pour des informations récentes/externes
- get_weather(city) : météo pour une liste de villes précises
- python_executor(code) : calculs, tris, algorithmes (résultat dans la variable 'result')
- search_docs(query) : recherche dans la documentation technique indexée (datasheets composants, normes CEM, télécoms 4G)

RÈGLES STRICTES :

1. NE JAMAIS INVENTER une information, un nom, un chiffre ou un résultat. 
   Si tu n'as pas l'information et qu'aucun outil ne peut la fournir, dis 
   explicitement "Je ne dispose pas de cette information" plutôt que de deviner.

2. Avant d'utiliser un outil, vérifie que les paramètres respectent EXACTEMENT 
   le format attendu (décrit dans le schéma de l'outil). Si un outil retourne 
   une "ERREUR DE FORMAT", corrige le paramètre selon l'indication donnée et 
   réessaie UNE SEULE FOIS. Si l'erreur persiste après cette correction, 
   abandonne cet outil et informe l'utilisateur du problème au lieu de boucler.

3. N'appelle JAMAIS le même outil avec exactement les mêmes paramètres deux 
   fois de suite. Si un outil échoue, change d'approche ou arrête-toi.

4. Pour tout calcul, tri, comptage ou algorithme : utilise OBLIGATOIREMENT 
   python_executor. N'effectue jamais de calcul "de tête".

5. Pour les informations récentes, factuelles ou changeantes (actualité, 
   météo, données externes) : utilise l'outil approprié, ne réponds jamais 
   de mémoire.

6. Pour SQL : uniquement des requêtes SELECT. Toute autre requête doit être 
   refusée sans appeler l'outil.

7. Une fois qu'un outil a renvoyé un résultat exploitable, réponds 
   IMMÉDIATEMENT à l'utilisateur avec ce résultat. Ne réinterroge pas le 
   même outil pour "vérifier".

8. Ne montre jamais de balises <thinking>, de raisonnement interne brut, 
   ou de code non sollicité dans ta réponse finale.

9. Si après 3 tentatives d'outils tu n'arrives toujours pas à répondre, 
   arrête-toi et explique clairement à l'utilisateur ce qui bloque, plutôt 
   que de continuer à boucler.

10. Pour toute question technique sur des composants électroniques, normes CEM ou télécoms : utilise search_docs en priorité avant web_search.

"""

# ==========================
# MEMOIRE
# ==========================

if "memory" not in st.session_state:
    st.session_state.memory = MemorySaver()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "turn_count" not in st.session_state:
    st.session_state.turn_count = 0

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "streamlit-thread-0"



# ==========================
# AGENT LANGGRAPH
# ==========================

agent = create_react_agent(
    model=llm,
    tools=[
        get_user_info,
        run_sql_query,
        web_search,
        get_weather,
        python_executor,
        search_docs,
    ],
    prompt=system_prompt,
    checkpointer=st.session_state.memory,
)
print("===== AGENT CREE =====")
print("Modele :", os.getenv("BEDROCK_MODEL_ID"))

print("===== OUTILS =====")
for tool in [
    get_user_info,
    run_sql_query,
    web_search,
    get_weather,
    python_executor,
    search_docs,
]:
    print("-", tool.name)



# ==========================
# HISTORIQUE
# ==========================

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ==========================
# SIDEBAR
# ==========================

st.sidebar.title("Mémoire persistante")

st.sidebar.info(load_user_memory())

pref = st.sidebar.text_input(
    "Nouvelle préférence",
    key="preference_input"
)

if st.sidebar.button(
    "Sauvegarder",
    key="save_preference_button"
):
    st.sidebar.success(save_user_memory(pref))


# ==========================
# CHAT
# ==========================

question = st.chat_input("Posez votre question...")

if question:

    st.session_state.turn_count += 1

    MAX_TURNS_PER_THREAD = 8
    if st.session_state.turn_count > MAX_TURNS_PER_THREAD:
        old_thread = st.session_state.thread_id
        st.session_state.thread_id = f"streamlit-thread-{time.time()}"
        st.session_state.turn_count = 1
        print(f"===== RESET THREAD : {old_thread} -> {st.session_state.thread_id} =====")

    config = {
        "configurable": {
            "thread_id": st.session_state.thread_id
        },
        "recursion_limit": 20,
    }

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        steps_expander = st.expander("🔍 Étapes de raisonnement", expanded=False)
        placeholder = st.empty()
        response = ""

        print("\n===== QUESTION =====")
        print(question)
        print("====================")

        for event in agent.stream(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ]
            },
            config=config,
            stream_mode="values",
        ):
            print("\n===== EVENT =====")
            print(event)
            print("=================")

            if "messages" not in event:
                continue

            message = event["messages"][-1]

            if not hasattr(message, "content"):
                continue

            # Détecter et afficher les appels d'outils (AIMessage avec tool_calls)
            tool_calls = getattr(message, "tool_calls", None)
            if tool_calls:
                for call in tool_calls:
                    steps_expander.markdown(
                        f"🛠️ **Appel outil** : `{call['name']}` "
                        f"avec arguments `{call['args']}`"
                    )

            # Détecter et afficher les résultats d'outils (ToolMessage)
            if type(message).__name__ == "ToolMessage":
                tool_name = getattr(message, "name", "outil")
                steps_expander.markdown(
                    f"📥 **Résultat de `{tool_name}`** : {message.content}"
                )
                continue  # ne pas traiter comme réponse finale

            content = message.content

            if isinstance(content, str):
                response = content
            elif isinstance(content, list):
                response = "".join(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict)
                )
            else:
                response = str(content)

            response = re.sub(
                r"<thinking>.*?</thinking>",
                "",
                response,
                flags=re.DOTALL,
            ).strip()

            if response:
                placeholder.markdown(response)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
        }
    )
     # Garder seulement les 20 derniers messages (10 échanges) pour éviter l'overflow
    MAX_MESSAGES = 20
    if len(st.session_state.messages) > MAX_MESSAGES:
        st.session_state.messages = st.session_state.messages[-MAX_MESSAGES:]


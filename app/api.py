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
from dotenv import load_dotenv
from ddgs import DDGS
from tavily import TavilyClient
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from langchain_aws import ChatBedrock
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

# ==========================
# Chargement configuration
# ==========================

load_dotenv()

tavily_client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

# ==========================
# CACHE SIMPLE (TTL)
# ==========================

CACHE_TTL_SECONDS = 600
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
# MODELE BEDROCK
# ==========================

llm = ChatBedrock(
    model_id=os.getenv("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0"),
    region_name=os.getenv("AWS_BEDROCK_REGION"),
    model_kwargs={
        "maxTokens": 400,
        "temperature": 0.2,
    },
)

# ==========================
# SCHEMAS PYDANTIC
# ==========================

class UserInfoInput(BaseModel):
    user_id: str = Field(description="ID numérique entre 1 et 10.")

class SQLQueryInput(BaseModel):
    query: str = Field(description="Requête SQL SELECT uniquement.")

class WebSearchInput(BaseModel):
    query: str = Field(description="Termes de recherche concis (3 à 8 mots).")

class WeatherInput(BaseModel):
    city: str = Field(description="Ville parmi : tunis, sfax, sousse, paris, london, rome, new york.")

class PythonExecutorInput(BaseModel):
    code: str = Field(description="Code Python avec résultat dans variable 'result'.")

# ==========================
# TOOLS
# ==========================

@tool(args_schema=UserInfoInput)
def get_user_info(user_id: str) -> str:
    """Récupère les informations d'un utilisateur."""
    if not user_id.strip().isdigit():
        return "ERREUR DE FORMAT : user_id doit être un nombre entre 1 et 10."
    try:
        response = requests.get(
            f"https://jsonplaceholder.typicode.com/users/{user_id}",
            timeout=10
        )
        response.raise_for_status()
        data = response.json()
        return (
            f"Nom : {data['name']}\n"
            f"Email : {data['email']}\n"
            f"Ville : {data['address']['city']}\n"
            f"Entreprise : {data['company']['name']}"
        )
    except Exception as e:
        return f"ERREUR API : {e}"

@tool(args_schema=SQLQueryInput)
def run_sql_query(query: str) -> str:
    """Exécute uniquement des requêtes SQL SELECT."""
    if not query.strip().lower().startswith("select"):
        return "ERREUR : seules les requêtes SELECT sont autorisées."
    try:
        conn = sqlite3.connect("database/company.db")
        cur = conn.cursor()
        cur.execute(query)
        rows = cur.fetchall()
        conn.close()
        return str(rows) if rows else "Aucun résultat."
    except Exception as e:
        return f"ERREUR SQL : {e}. Vérifie la syntaxe."

@tool(args_schema=WebSearchInput)
def web_search(query: str) -> str:
    """Recherche Web avec DuckDuckGo puis Tavily."""
    if not query.strip():
        return "ERREUR DE FORMAT : requête vide."
    cache_key = f"search:{query.lower().strip()}"
    cached = get_from_cache(cache_key)
    if cached:
        return cached
    try:
        results = list(DDGS().text(query, max_results=3))
        if results:
            text = "".join(
                f"Titre : {r.get('title')}\nRésumé : {r.get('body')}\nLien : {r.get('href')}\n\n"
                for r in results
            )
            result = text[:1500]
            set_in_cache(cache_key, result)
            return result
    except Exception:
        pass
    try:
        response = tavily_client.search(query=query, max_results=3, search_depth="basic")
        text = "".join(
            f"Titre : {r['title']}\nRésumé : {r['content']}\nLien : {r['url']}\n\n"
            for r in response["results"]
        )
        result = text[:1500]
        set_in_cache(cache_key, result)
        return result
    except Exception as e:
        return f"ERREUR RECHERCHE : {e}."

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
        return f"ERREUR : ville '{city}' inconnue. Villes disponibles : {', '.join(villes.keys())}."
    cache_key = f"weather:{city}"
    cached = get_from_cache(cache_key)
    if cached:
        return cached
    lat, lon = villes[city]
    try:
        data = requests.get(
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,relative_humidity_2m,wind_speed_10m",
            timeout=10
        ).json()["current"]
        result = (
            f"Température : {data['temperature_2m']} °C\n"
            f"Humidité : {data['relative_humidity_2m']} %\n"
            f"Vent : {data['wind_speed_10m']} km/h"
        )
        set_in_cache(cache_key, result)
        return result
    except Exception as e:
        return f"ERREUR MÉTÉO : {e}."

python_globals = {
    "__builtins__": {
        "print": print, "range": range, "len": len,
        "sum": sum, "min": min, "max": max, "sorted": sorted,
        "enumerate": enumerate, "abs": abs, "int": int,
        "float": float, "str": str, "list": list,
        "dict": dict, "set": set, "tuple": tuple,
    }
}

@tool(args_schema=PythonExecutorInput)
def python_executor(code: str) -> str:
    """Génère et exécute du code Python. Résultat dans variable 'result'."""
    global python_globals
    if "result" not in code:
        return "ERREUR DE FORMAT : assigne le résultat à une variable nommée 'result'."
    output = io.StringIO()
    try:
        python_globals.pop("result", None)
        with contextlib.redirect_stdout(output):
            exec(code, python_globals, python_globals)
        if "result" in python_globals:
            return str(python_globals["result"])
        printed = output.getvalue().strip()
        return printed if printed else "Code exécuté, aucune variable 'result' trouvée."
    except Exception as e:
        return f"ERREUR D'EXÉCUTION : {e}."

# ==========================
# SYSTEM PROMPT
# ==========================

system_prompt = """
Tu es un agent IA autonome utilisant LangGraph, avec accès à des outils précis.

OUTILS DISPONIBLES :
- get_user_info(user_id) : infos utilisateur (id 1 à 10)
- run_sql_query(query) : requête SQL SELECT en lecture seule
- web_search(query) : recherche web pour informations récentes
- get_weather(city) : météo pour villes précises
- python_executor(code) : calculs et algorithmes (résultat dans 'result')

RÈGLES STRICTES :
1. Ne jamais inventer une information.
2. Corriger les paramètres d'outils une seule fois en cas d'erreur, puis abandonner.
3. Ne jamais appeler le même outil avec les mêmes paramètres deux fois.
4. Utiliser python_executor pour tout calcul.
5. Répondre immédiatement après un résultat exploitable.
6. SQL en SELECT uniquement.
7. Arrêter après 3 tentatives échouées et expliquer le problème.
"""

# ==========================
# AGENT
# ==========================

memory = MemorySaver()

agent = create_react_agent(
    model=llm,
    tools=[get_user_info, run_sql_query, web_search, get_weather, python_executor],
    prompt=system_prompt,
    checkpointer=memory,
)

# ==========================
# FASTAPI
# ==========================

app = FastAPI(
    title="Agent IA Autonome — API REST",
    description="API REST pour interagir avec l'agent IA AWS Bedrock + LangChain",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================
# SCHEMAS API
# ==========================

class ChatRequest(BaseModel):
    question: str = Field(description="Question posée à l'agent.")
    thread_id: str = Field(default="api-thread", description="ID de session pour la mémoire.")

class ChatResponse(BaseModel):
    response: str
    thread_id: str
    tools_used: list[str]

# ==========================
# ENDPOINTS
# ==========================

@app.get("/health")
def health():
    """Vérifie que l'API est opérationnelle."""
    return {"status": "ok", "model": os.getenv("BEDROCK_MODEL_ID")}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Envoie une question à l'agent et retourne sa réponse."""

    config = {
        "configurable": {"thread_id": request.thread_id},
        "recursion_limit": 20,
    }

    response_text = ""
    tools_used = []

    for event in agent.stream(
        {"messages": [{"role": "user", "content": request.question}]},
        config=config,
        stream_mode="values",
    ):
        if "messages" not in event:
            continue

        message = event["messages"][-1]

        # Collecter les outils utilisés
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            for call in tool_calls:
                if call["name"] not in tools_used:
                    tools_used.append(call["name"])

        # Ignorer les ToolMessages
        if type(message).__name__ == "ToolMessage":
            continue

        content = message.content
        if isinstance(content, str):
            response_text = content
        elif isinstance(content, list):
            response_text = "".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict)
            )

        # Nettoyer les balises thinking
        response_text = re.sub(
            r"<thinking>.*?</thinking>",
            "",
            response_text,
            flags=re.DOTALL,
        ).strip()

    return ChatResponse(
        response=response_text,
        thread_id=request.thread_id,
        tools_used=tools_used,
    )
import time
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from ddgs import DDGS
from tavily import TavilyClient
import os

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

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


class WebSearchInput(BaseModel):
    query: str = Field(
        description="Termes de recherche concis (3 à 8 mots), pas une phrase complète."
    )


@tool(args_schema=WebSearchInput)
def web_search(query: str) -> str:
    """Recherche Web avec DuckDuckGo puis Tavily en fallback."""

    if not query.strip():
        return (
            "ERREUR DE FORMAT : la requête de recherche est vide. "
            "Fournis des termes de recherche concis (3 à 8 mots)."
        )

    cache_key = f"search:{query.lower().strip()}"
    cached = get_from_cache(cache_key)
    if cached:
        return cached

    try:
        results = list(DDGS().text(query, max_results=3))
        if results:
            # Format neutre (pas de labels repetes type "Titre:/Resume:/Lien:")
            # pour laisser le LLM synthetiser au lieu de reproduire une liste.
            text = "\n\n".join(
                f"{r.get('title')} ({r.get('href')}) : {r.get('body')}"
                for r in results
            )
            result = text[:1500]
            set_in_cache(cache_key, result)
            return result
    except Exception:
        pass

    try:
        response = tavily_client.search(query=query, max_results=3, search_depth="basic")
        if not response["results"]:
            result = "Aucun résultat trouvé pour cette recherche."
            set_in_cache(cache_key, result)
            return result
        text = "\n\n".join(
            f"{r['title']} ({r['url']}) : {r['content']}"
            for r in response["results"]
        )
        result = text[:1500]
        set_in_cache(cache_key, result)
        return result
    except Exception as e:
        return (
            f"ERREUR RECHERCHE : {e}. "
            "Reformule la requête avec des termes plus simples et réessaie."
        )
import time
import requests
from pydantic import BaseModel, Field
from langchain_core.tools import tool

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


class WeatherInput(BaseModel):
    city: str = Field(
        description="Nom de ville en minuscules, uniquement parmi : tunis, sfax, sousse, paris, london, rome, new york."
    )


@tool(args_schema=WeatherInput)
def get_weather(city: str) -> str:
    """Retourne la météo actuelle pour une ville donnée."""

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
        return cached

    lat, lon = villes[city]

    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,wind_speed_10m"
    )

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()["current"]
        result = (
            f"Température : {data['temperature_2m']} °C\n"
            f"Humidité : {data['relative_humidity_2m']} %\n"
            f"Vent : {data['wind_speed_10m']} km/h"
        )
        set_in_cache(cache_key, result)
        return result
    except Exception as e:
        return f"ERREUR MÉTÉO : {e}. Réessaie dans quelques instants." 
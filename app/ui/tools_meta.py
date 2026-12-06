"""Liste des outils de l'agent, partagee entre la sidebar et l'ecran d'accueil.
Icones : Fluent Emoji 3D (Microsoft, MIT) dans app/static/icons/."""

GENERAL_TOOLS = [
    ("web_search.png", "Web Search", "DuckDuckGo + Tavily"),
    ("database.png", "SQL", "Read-only database"),
    ("user_api.png", "User API", "REST endpoint"),
    ("weather.png", "Weather", "Open-Meteo"),
    ("python.png", "Python", "NumPy · SciPy · Matplotlib"),
    ("rag.png", "RAG", "FAISS + Amazon Titan"),
]

# Conserve pour compatibilite (ex: comptage total dans le bloc Session de la sidebar).
TOOLS = GENERAL_TOOLS

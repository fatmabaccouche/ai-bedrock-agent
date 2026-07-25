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

ELECTRONICS_TOOLS = [
    ("filter.png", "Filter Designer", "Butterworth · Chebyshev · Ellip"),
    ("cem.png", "CEM Checker", "EN 55032 · CISPR 22"),
    ("modulation.png", "Modulation Simulator", "ASK · FSK · BPSK · QPSK"),
    ("link_budget.png", "Link Budget", "Bilan de liaison RF"),
    ("sensor.png", "Sensor Analyzer", "CSV · anomalies · FFT · tendance"),
    ("sensor.png", "Capteur temps reel (beta)", "Port serie · mode simulation"),
    ("cem.png", "Instrument SCPI (beta)", "Connexion analyseur EMI · mode simulation"),
    ("cem.png", "Etude CEM complete", "Marges + solutions automatiques"),
]

# Conserve pour compatibilite (ex: comptage total dans le bloc Session de la sidebar).
TOOLS = GENERAL_TOOLS + ELECTRONICS_TOOLS

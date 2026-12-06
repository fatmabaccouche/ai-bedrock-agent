import re
from html import escape
from app.ui.icons import icon

SUGGESTED = [
    "What's the weather like in Tunis?",
    "Search the web for the latest AI news",
    "Trace la FFT d'un signal sinusoïdal 50Hz",
    "Characteristics of LM741 op-amp",
    "Design a Butterworth lowpass filter",
]

# 4 cartes d'action sur l'ecran d'accueil : (icone, titre, description,
# question prefilie, teinte de fond de l'icone -- meme mecanique que les
# pastilles SUGGESTED ci-dessus, pas une nouvelle logique). La teinte reste
# dans la palette bleu/orange/vert existante (pas de nouvelle couleur),
# juste variee par carte pour l'effet visuel demande. Chaque question
# prefilie declenche reellement l'outil nomme : web_search,
# python_executor (FFT/signal), filter_designer, et les outils
# electronique/CEM (Electronics help).
ACTION_CARDS = [
    (
        "search", "Search AI news",
        "Get the latest information from trusted sources.",
        "Search the web for the latest AI news",
        "blue",
    ),
    (
        "activity", "Analyze a signal",
        "Process and visualize signal data.",
        "Trace la FFT d'un signal sinusoïdal 50Hz",
        "green",
    ),
    (
        "sliders_horizontal", "Design a filter",
        "Calculate and analyze filter parameters.",
        "Design a Butterworth lowpass filter",
        "green",
    ),
    (
        "cpu", "Electronics help",
        "Get support on electronic components and circuits.",
        "Quels sont les mécanismes de couplage électromagnétique ?",
        "orange",
    ),
]


CITATION_RE = re.compile(
    r"\(Source\s*:\s*([^,()]+?)(?:,\s*p\.?\s*([\d,\-\s]+))?\)",
    re.IGNORECASE,
)


def extract_citations(text: str) -> list:
    """Extrait les citations '(Source: fichier, ...)' d'une reponse en
    donnees structurees (reutilise CITATION_RE, deja utilise par
    style_citations ci-dessous pour l'affichage inline -- meme source de
    verite, pas une extraction inventee separement). Utilise pour peupler
    "Useful Sources" dans le panneau de droite."""
    return [
        {"file": m.group(1).strip(), "detail": (m.group(2) or "").strip()}
        for m in CITATION_RE.finditer(text)
    ]


def style_citations(text: str) -> str:
    """Transforme les citations '(Source: fichier.pdf, p.X)' en badges stylises."""
    escaped = escape(text)

    def repl(m):
        fname = m.group(1).strip()
        page = m.group(2).strip() if m.group(2) else None
        page_html = f'<span class="citation-page">p.{page}</span>' if page else ""
        return (
            f'<span class="citation-chip">'
            f'{icon("book_open", size=11, color="#005A9C")}'
            f'<span class="citation-file">{fname}</span>{page_html}'
            f'</span>'
        )

    return CITATION_RE.sub(repl, escaped)


ASSISTANT_AVATAR = "app/static/icons/robot.png"

_RAG_TOOLS = {"search_docs", "search_communication_docs", "search_cem_course_docs"}

_TOOL_LABELS = {
    "web_search": "Searched the web",
    "run_sql_query": "Queried the database",
    "get_user_info": "Looked up user info",
    "get_weather": "Checked the weather",
    "python_executor": "Ran a calculation",
    "filter_designer": "Designed a filter",
    "filter_time_response": "Analyzed filter response",
    "filter_auto_design": "Computed filter order",
    "filter_compare": "Compared filter families",
    "filter_component_values": "Computed component values",
    "filter_transfer_function_analysis": "Analyzed a transfer function",
    "cem_checker": "Checked CEM compliance",
    "cem_sweep_checker": "Checked CEM compliance (sweep)",
    "etude_compatibilite": "Ran a CEM compatibility study",
    "scpi_sweep_request": "Connected to a measurement instrument",
    "cem_inductive_coupling": "Computed inductive coupling",
    "modulation_simulator": "Simulated a modulation scheme",
    "rf_link_budget": "Computed an RF link budget",
    "sensor_data_analyzer": "Analyzed sensor data",
    "live_sensor_reading": "Read live sensor data",
    "scpi_modulation_bench": "Connected to a modulation bench",
}


def _friendly_tool_label(name: str) -> str:
    if name in _RAG_TOOLS:
        return "Searched the knowledge base (RAG)"
    if name in _TOOL_LABELS:
        return _TOOL_LABELS[name]
    if "power" in name or name in {
        "chopper_designer", "smps_isolated_designer", "smps_bridge_designer",
        "inverter_analyzer", "rectifier_analyzer", "reversible_chopper_analyzer",
        "three_phase_inverter_analyzer", "three_phase_rectifier_analyzer",
    }:
        return "Analyzed a power converter"
    return f"Used tool: {name}"


def build_activity_steps(tool_names: list) -> list:
    """Construit le checklist d'activite haut-niveau affiche apres chaque
    tour -- reflete uniquement ce qui s'est REELLEMENT passe ce tour (noms
    d'outils reellement appeles, dedupliques, dans l'ordre), jamais une
    sequence fixe jouee quel que soit le contenu reel. Pas d'arguments ni
    de contenu brut d'outil ici (ca reste dans l'expander "Reasoning") --
    uniquement des libelles haut-niveau, pour ne jamais exposer de
    raisonnement interne detaille."""
    steps = ["Understood your request"]
    seen = set()
    for name in tool_names:
        label = _friendly_tool_label(name)
        if label not in seen:
            steps.append(label)
            seen.add(label)
    steps.append("Prepared response")
    return steps


def detect_language(text: str) -> str:
    if sum(1 for c in text if '؀' <= c <= 'ۿ') > 2:
        return "arabic"
    # "a" et "trace" retires : "a" collisionne avec la preposition
    # francaise "a" (accent souvent omis a la frappe), et "trace" est
    # exactement le verbe francais "tracer" a l'imperatif (utilise tel
    # quel dans les pastilles de suggestion, ex: "Trace la FFT ...").
    # Les deux faisaient basculer a tort des questions francaises en
    # detection anglaise.
    english = [
        "what", "how", "why", "when", "where", "who", "is", "are",
        "the", "an", "tell", "give", "show", "explain", "describe",
        "can", "could", "characteristics", "limits", "design",
    ]
    if any(w in text.lower().split() for w in english):
        return "english"
    return "french"


def inject_language_instruction(question: str) -> str:
    lang = detect_language(question)
    if lang == "arabic":
        return "أجب على هذا السؤال باللغة العربية فقط:\n" + question
    elif lang == "english":
        return "Answer this question in English only:\n" + question
    return "Réponds à cette question en français uniquement:\n" + question

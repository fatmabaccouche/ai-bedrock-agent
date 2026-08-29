import re
from html import escape
from app.ui.icons import icon

SUGGESTED = [
    "What's the weather like in Tunis?",
    "Search the web for the latest AI news",
    "Trace la FFT d'un signal sinusoïdal 50Hz",
    "Characteristics of LM741 op-amp",
    "Design a Butterworth lowpass filter",
    "Quels sont les mécanismes de couplage électromagnétique ?",
]


CITATION_RE = re.compile(
    r"\(Source\s*:\s*([^,()]+?)(?:,\s*p\.?\s*([\d,\-\s]+))?\)",
    re.IGNORECASE,
)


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

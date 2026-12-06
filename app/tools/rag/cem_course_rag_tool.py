from pydantic import BaseModel, Field
from langchain_core.tools import tool

from app.tools.rag.rag_tool import build_context

_HEADER_KEYS = ("H1", "H2", "H3", "H4")


def _location_of(metadata: dict) -> str:
    """Chemin de chapitre/section a partir des metadonnees d'en-tete
    Markdown (H1 > H2 > ...), pose par index_docs_cem_course*.py via
    MarkdownHeaderTextSplitter -- meme logique que communication_rag_tool.py."""
    path = [metadata[k] for k in _HEADER_KEYS if metadata.get(k)]
    return " > ".join(path) if path else "section inconnue"


class SearchCemCourseDocsInput(BaseModel):
    query: str = Field(
        description="Question precise sur le cours CEM (compatibilite electromagnetique)."
    )


def create_search_cem_course_docs_tool(vectorstore):

    @tool(args_schema=SearchCemCourseDocsInput)
    def search_cem_course_docs(query: str) -> str:
        """
        Recherche dans le cours CEM (introduction a la CEM, ondes
        electromagnetiques, modes de couplage : mode commun, mode
        differentiel, couplage capacitif/inductif/rayonnement, decibels,
        normes et classes CEM, decharge electrostatique). A utiliser en
        priorite sur search_docs des que la question porte sur ce cours
        (ex: "d'apres mon cours CEM...", mode commun, mode differentiel,
        couplage rayonnement) -- corpus separe des datasheets/normes
        officielles (search_docs) et du cours communication
        (search_communication_docs) pour ne pas diluer la pertinence des
        trois.
        """
        if vectorstore is None:
            return "ERREUR : index du cours CEM non disponible."

        if not query.strip():
            return "ERREUR : requete vide."

        try:
            docs = vectorstore.similarity_search(query, k=5)
            if not docs:
                return "Aucun passage pertinent trouve dans le cours CEM."

            context, _ = build_context(docs, location_of=_location_of)

            if not context:
                return "Aucun passage pertinent trouve dans le cours CEM."

            return (
                f"QUESTION : {query}\n\n"
                f"EXTRAITS PERTINENTS DU COURS :\n\n{context}\n"
                f"INSTRUCTIONS : Utilise le vocabulaire exact du cours. "
                f"Cite chaque source : (Source: fichier.md, chapitre/section)."
            )

        except Exception as e:
            return f"ERREUR RAG : {e}."

    return search_cem_course_docs

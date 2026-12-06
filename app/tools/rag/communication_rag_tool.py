from pydantic import BaseModel, Field
from langchain_core.tools import tool

from app.tools.rag.rag_tool import build_context

_HEADER_KEYS = ("H1", "H2", "H3", "H4")


def _location_of(metadata: dict) -> str:
    """Chemin de chapitre/section a partir des metadonnees d'en-tete
    Markdown (H1 > H2 > ...), pose par index_docs_communication*.py via
    MarkdownHeaderTextSplitter. Pas de numero de page pour du Markdown --
    la citation reference donc la section, pas une page."""
    path = [metadata[k] for k in _HEADER_KEYS if metadata.get(k)]
    return " > ".join(path) if path else "section inconnue"


class SearchCommunicationDocsInput(BaseModel):
    query: str = Field(
        description="Question precise sur le cours de communication analogique."
    )


def create_search_communication_docs_tool(vectorstore):

    @tool(args_schema=SearchCommunicationDocsInput)
    def search_communication_docs(query: str) -> str:
        """
        Recherche dans le cours de communication analogique (modulation
        d'amplitude DBSP/DBAP/BLU, modulation angulaire FM/PM, indice de
        modulation, bande de Carson, modulateur VARICAP, demodulation par
        discriminateur ou PLL). A utiliser en priorite sur search_docs des
        que la question porte sur ce cours (ex: "d'apres mon cours...",
        indice de modulation, bande de Carson) -- corpus separe des
        datasheets/normes CEM pour ne pas diluer la pertinence des deux.
        """
        if vectorstore is None:
            return "ERREUR : index du cours de communication non disponible."

        if not query.strip():
            return "ERREUR : requete vide."

        try:
            docs = vectorstore.similarity_search(query, k=5)
            if not docs:
                return "Aucun passage pertinent trouve dans le cours de communication."

            context, _ = build_context(docs, location_of=_location_of)

            if not context:
                return "Aucun passage pertinent trouve dans le cours de communication."

            return (
                f"QUESTION : {query}\n\n"
                f"EXTRAITS PERTINENTS DU COURS :\n\n{context}\n"
                f"INSTRUCTIONS : Utilise le vocabulaire exact du cours. "
                f"Cite chaque source : (Source: fichier.md, chapitre/section)."
            )

        except Exception as e:
            return f"ERREUR RAG : {e}."

    return search_communication_docs

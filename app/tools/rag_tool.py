import os
from pydantic import BaseModel, Field
from langchain_core.tools import tool


class SearchDocsInput(BaseModel):
    query: str = Field(
        description="Question technique précise pour rechercher dans la documentation."
    )


def create_search_docs_tool(vectorstore):
    """Crée l'outil search_docs avec citations explicites."""

    @tool(args_schema=SearchDocsInput)
    def search_docs(query: str) -> str:
        """
        Recherche dans la documentation technique indexée :
        datasheets composants (LM741, NE555, LM158), normes CEM
        (EN 55032, CISPR 22), télécoms (4G LTE).
        Retourne les extraits pertinents avec leurs sources exactes.
        Utilise TOUJOURS cet outil pour les questions techniques sur ces documents.
        """
        if vectorstore is None:
            return (
                "ERREUR : index documentaire non disponible. "
                "Lancez d'abord app/index_docs.py."
            )

        if not query.strip():
            return "ERREUR DE FORMAT : la requête est vide."

        try:
            docs = vectorstore.similarity_search(query, k=4)

            if not docs:
                return "Aucun document pertinent trouvé."

            result = "EXTRAITS PERTINENTS TROUVES :\n\n"
            for i, doc in enumerate(docs, 1):
                source = doc.metadata.get("source", "inconnu")
                page = doc.metadata.get("page", "?")
                filename = os.path.basename(source)
                result += (
                    f"[EXTRAIT {i}]\n"
                    f"Source : {filename}\n"
                    f"Page : {page + 1}\n"
                    f"Contenu : {doc.page_content}\n"
                    f"{'─' * 40}\n\n"
                )

            result += (
                "\nINSTRUCTION : Dans ta réponse finale, cite explicitement "
                "les sources en indiquant (Source: nom_fichier, p.X) après "
                "chaque information importante."
            )

            return result[:3000]

        except Exception as e:
            return f"ERREUR RAG : {e}."

    return search_docs
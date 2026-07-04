import os
from pydantic import BaseModel, Field
from langchain_core.tools import tool


class SearchDocsInput(BaseModel):
    query: str = Field(
        description="Question technique précise pour rechercher dans la documentation (datasheets, normes CEM, télécoms). Ex: 'tension nominale condensateur MKP', 'limites émissions CISPR 22'."
    )


def create_search_docs_tool(vectorstore):
    """Crée l'outil search_docs avec le vectorstore injecté."""

    @tool(args_schema=SearchDocsInput)
    def search_docs(query: str) -> str:
        """
        Recherche dans la documentation technique indexée :
        datasheets de composants électroniques (LM741, NE555, LM158),
        normes CEM (EN 55032, CISPR 22), et télécoms (4G LTE).
        Utilise cet outil pour toute question technique sur ces documents.
        """
        if vectorstore is None:
            return (
                "ERREUR : l'index documentaire n'est pas disponible. "
                "Lancez d'abord app/index_docs.py pour indexer les documents."
            )

        if not query.strip():
            return "ERREUR DE FORMAT : la requête est vide."

        try:
            docs = vectorstore.similarity_search(query, k=4)

            if not docs:
                return "Aucun document pertinent trouvé pour cette question."

            result = ""
            for i, doc in enumerate(docs, 1):
                source = doc.metadata.get("source", "inconnu")
                page = doc.metadata.get("page", "?")
                filename = os.path.basename(source)
                result += (
                    f"[Source {i} : {filename}, page {page}]\n"
                    f"{doc.page_content}\n\n"
                )

            return result[:2000]

        except Exception as e:
            return f"ERREUR RAG : {e}."

    return search_docs
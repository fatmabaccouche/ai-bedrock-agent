import os
from pydantic import BaseModel, Field
from langchain_core.tools import tool


class SearchDocsInput(BaseModel):
    query: str = Field(
        description="Question technique precise."
    )
    document_filter: str = Field(
        default="",
        description="Nom du fichier PDF a cibler (optionnel). Ex: 'lm741.pdf', "
        "'EN_55032_2012.pdf', 'CISPR-22-2005.pdf', 'ne555.pdf', 'lm158.pdf'. "
        "Laisser vide pour chercher dans tous les documents."
    )


def create_search_docs_tool(vectorstore):

    @tool(args_schema=SearchDocsInput)
    def search_docs(query: str, document_filter: str = "") -> str:
        """
        Recherche dans la documentation technique indexee :
        - lm741.pdf : ampli-op LM741 (tensions, courants, gain)
        - ne555.pdf : timer NE555
        - lm158.pdf : ampli-op LM158
        - EN_55032_2012.pdf : norme CEM EN 55032
        - CISPR-22-2005.pdf : norme CEM CISPR 22
        - T-TUT-IMT-2017-1-PDF-E.pdf : telecoms IMT
        Utilise document_filter pour cibler un fichier specifique.
        """
        if vectorstore is None:
            return "ERREUR : index non disponible."

        if not query.strip():
            return "ERREUR : requete vide."

        try:
            # Recherche large
            docs = vectorstore.similarity_search(query, k=10)

            if not docs:
                return "Aucun document pertinent trouve."

            # Filtrage par document si specifie
            if document_filter.strip():
                filter_name = document_filter.strip().lower()
                filtered = [
                    d for d in docs
                    if filter_name in os.path.basename(
                        d.metadata.get("source", "")
                    ).lower()
                ]
                if filtered:
                    docs = filtered
                else:
                    return (
                        f"Aucun resultat dans '{document_filter}'. "
                        f"Documents disponibles : lm741.pdf, ne555.pdf, lm158.pdf, "
                        f"EN_55032_2012.pdf, CISPR-22-2005.pdf."
                    )
            else:
                # Sans filtre : garder les 5 meilleurs
                docs = docs[:5]

            # Construction du contexte
            context = ""
            sources_vues = set()

            for i, doc in enumerate(docs, 1):
                source = doc.metadata.get("source", "inconnu")
                page = doc.metadata.get("page", 0)
                filename = os.path.basename(source)
                key = f"{filename}_p{page}"

                if key in sources_vues:
                    continue
                sources_vues.add(key)

                context += (
                    f"[SOURCE {i} — {filename}, page {page + 1}]\n"
                    f"{doc.page_content}\n"
                    f"{'─' * 40}\n\n"
                )

            return (
                f"QUESTION : {query}\n\n"
                f"EXTRAITS PERTINENTS :\n\n{context}\n"
                f"INSTRUCTIONS : Extrais les valeurs numeriques precises. "
                f"Cite chaque source : (Source: fichier.pdf, p.X)."
            )[:4000]

        except Exception as e:
            return f"ERREUR RAG : {e}."

    return search_docs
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


# Budget de longueur pour le CONTEXTE seul (extraits de documents). Les
# instructions finales (question + consigne de citation) sont ajoutees APRES
# ce budget et ne sont jamais tronquees -- voir Fix 2 dans search_docs.
_CONTEXT_BUDGET_CHARS = 3000
_MAX_EXTRACT_CHARS = 800

# Nombre de candidats a examiner AVANT filtrage par document (fetch_k FAISS)
# quand document_filter est fourni. Le corpus de ce projet est domine par un
# seul gros document (T-TUT-IMT, ~76% des chunks) : une recherche globale a
# k=10 peut ne renvoyer AUCUN chunk d'un document plus petit (ex: ne555.pdf,
# CISPR-22-2005.pdf) meme quand la question porte clairement dessus (verifie
# empiriquement : "Comment configurer le timer en mode astable ?" ne renvoie
# QUE des chunks EN_55032 dans le top 10 global, alors que la question porte
# sur le NE555). fetch_k=100 donne une vraie chance aux petits documents.
_FETCH_K_WITH_FILTER = 100

_DOCUMENTS_DISPONIBLES = (
    "lm741.pdf, ne555.pdf, lm158.pdf, EN_55032_2012.pdf, CISPR-22-2005.pdf, "
    "T-TUT-IMT-2017-1-PDF-E.pdf"
)


def build_context(docs, location_of, budget_chars=_CONTEXT_BUDGET_CHARS, max_extract_chars=_MAX_EXTRACT_CHARS):
    """Construit le bloc de contexte avec budget de longueur, troncature
    individuelle par extrait et deduplication (Fix 2, corrige initialement
    pour search_docs) -- partagee par tous les outils RAG du projet pour ne
    pas redupliquer/re-casser cette logique. `location_of(metadata)` rend
    l'outil appelant libre de choisir comment identifier un extrait dans sa
    citation (numero de page pour un PDF, chapitre/section pour un
    Markdown, etc.), sans toucher au reste (budget, troncature, dedup).
    Retourne (contexte: str, nombre_de_sources: int)."""
    context = ""
    sources_vues = set()
    source_num = 0

    for doc in docs:
        source = doc.metadata.get("source", "inconnu")
        filename = os.path.basename(source)
        location = location_of(doc.metadata)
        key = f"{filename}_{location}"

        if key in sources_vues:
            continue
        sources_vues.add(key)

        if len(context) >= budget_chars:
            break

        content = doc.page_content
        if len(content) > max_extract_chars:
            content = content[:max_extract_chars] + " [...extrait tronque...]"

        source_num += 1
        context += (
            f"[SOURCE {source_num} — {filename}, {location}]\n"
            f"{content}\n"
            f"{'─' * 40}\n\n"
        )

    return context, source_num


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
            if document_filter.strip():
                # Filtre natif FAISS (parametre `filter`, callable ici plutot
                # qu'un dict d'egalite exacte : document_filter est une
                # sous-chaine, ex. "lm741" doit matcher "lm741.pdf", ce qu'une
                # correspondance exacte de metadata ne permettrait pas).
                # fetch_k=100 (au lieu du defaut 20) examine un pool de
                # candidats bien plus large AVANT filtrage, pour que les
                # documents peu representes dans l'index global aient une
                # vraie chance d'apparaitre -- voir _FETCH_K_WITH_FILTER.
                filter_name = document_filter.strip().lower()

                def _matches_filter(metadata, _name=filter_name):
                    return _name in os.path.basename(metadata.get("source", "")).lower()

                docs = vectorstore.similarity_search(
                    query, k=5, filter=_matches_filter, fetch_k=_FETCH_K_WITH_FILTER
                )
                if not docs:
                    return (
                        f"Aucun resultat dans '{document_filter}'. "
                        f"Documents disponibles : {_DOCUMENTS_DISPONIBLES}."
                    )
            else:
                docs = vectorstore.similarity_search(query, k=5)
                if not docs:
                    return "Aucun document pertinent trouve."

            # Construction du contexte avec budget de longueur explicite
            # (Fix 2) : chaque extrait est tronque individuellement (jamais
            # au milieu d'un mot sans le signaler) si le budget total du
            # CONTEXTE est depasse. Les instructions finales sont ajoutees
            # APRES, en dehors de ce budget, et ne sont donc jamais coupees.
            context, _ = build_context(
                docs, location_of=lambda md: f"page {md.get('page', 0) + 1}"
            )

            if not context:
                return "Aucun document pertinent trouve."

            return (
                f"QUESTION : {query}\n\n"
                f"EXTRAITS PERTINENTS :\n\n{context}\n"
                f"INSTRUCTIONS : Extrais les valeurs numeriques precises. "
                f"Cite chaque source : (Source: fichier.pdf, p.X)."
            )

        except Exception as e:
            return f"ERREUR RAG : {e}."

    return search_docs
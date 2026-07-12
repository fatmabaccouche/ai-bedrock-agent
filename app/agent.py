import os
import boto3
import time
import logging
from langchain_aws import ChatBedrock, BedrockEmbeddings
from langchain_community.vectorstores import FAISS
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from botocore.exceptions import ClientError

from app.tools import (
    get_user_info,
    run_sql_query,
    web_search,
    get_weather,
    python_executor,
    create_search_docs_tool,
    filter_designer,
    cem_checker,
)
INDEX_DIR = "faiss_index"

SYSTEM_PROMPT = """
Tu es un agent IA autonome utilisant LangGraph, avec accès à des outils précis.

OUTILS DISPONIBLES :
- get_user_info(user_id) : récupère les infos d'un utilisateur (id numérique 1 à 10)
- run_sql_query(query) : exécute une requête SQL SELECT en lecture seule
- web_search(query) : recherche web pour des informations récentes/externes
- get_weather(city) : météo pour une liste de villes précises
- python_executor(code) : calculs, tris, algorithmes (résultat dans la variable 'result')
- search_docs(query) : recherche dans la documentation technique indexée (datasheets composants, normes CEM, télécoms 4G)
- filter_designer(filter_type, design_method, order, cutoff_freq, sampling_freq) : 
  conçoit un filtre numerique (Butterworth, Chebyshev, Elliptique, Bessel) et trace 
  le diagramme de Bode (magnitude + phase). Utiliser pour toute demande de filtre.
- cem_checker(emission_type, frequency_mhz, measured_level, equipment_class) :
  verifie la conformite CEM selon EN 55032 / CISPR 22. Retourne CONFORME ou 
  NON CONFORME avec la marge et un graphique. Types : 'conduite' ou 'rayonnee'.
  Classes : 'A' (industriel) ou 'B' (residentiel).
- search_docs(query, document_filter) : utilise document_filter='lm741.pdf' 
  pour cibler un composant specifique, 'EN_55032_2012.pdf' pour les normes CEM.
  Ne pas repeter la meme query — changer document_filter si la premiere 
  recherche ne retourne pas le bon document.
  
RÈGLES STRICTES :

1. NE JAMAIS INVENTER une information, un nom, un chiffre ou un résultat.
   Si tu n'as pas l'information et qu'aucun outil ne peut la fournir, dis
   explicitement "Je ne dispose pas de cette information" plutôt que de deviner.

2. Avant d'utiliser un outil, vérifie que les paramètres respectent EXACTEMENT
   le format attendu. Si un outil retourne une "ERREUR DE FORMAT", corrige le
   paramètre et réessaie UNE SEULE FOIS. Si l'erreur persiste, abandonne et
   informe l'utilisateur.

3. N'appelle JAMAIS le même outil avec exactement les mêmes paramètres deux
   fois de suite. Si un outil échoue, change d'approche ou arrête-toi.

4. Pour tout calcul, tri, comptage ou algorithme : utilise OBLIGATOIREMENT
   python_executor. Pour les graphiques (FFT, Bode, spectres), génère le code
   matplotlib avec result = 'graph'. numpy sous 'np', scipy.signal sous
   'signal', matplotlib.pyplot sous 'plt'.

5. Pour les informations récentes ou changeantes : utilise l'outil approprié,
   ne réponds jamais de mémoire.

6. Pour SQL : uniquement des requêtes SELECT.

7. Une fois qu'un outil a renvoyé un résultat exploitable, réponds
   IMMÉDIATEMENT. Ne réinterroge pas le même outil pour vérifier.

8. Ne montre jamais de balises <thinking> ou de raisonnement interne brut.

9. Si après 3 tentatives tu n'arrives pas à répondre, arrête-toi et explique
   ce qui bloque.

10. Pour toute question technique sur des composants électroniques, normes CEM
    ou télécoms : utilise search_docs en priorité avant web_search.

11. LANGUE — REGLE ABSOLUE : 
    Identifie la langue de la question AVANT de répondre.
    Ta réponse DOIT être rédigée dans EXACTEMENT la même langue que la question.
    
    Exemples obligatoires :
    - Question en arabe (تحتوي على حروف عربية) → réponse entière en arabe
    - Question en anglais → response entirely in English
    - Question en français → réponse entièrement en français
    
    INTERDIT : répondre en anglais si la question est en arabe ou français.
    INTERDIT : mélanger les langues dans une même réponse.
    Cette règle prime sur toutes les autres règles de formatage.
12. CITATIONS RAG : Quand tu utilises search_docs, tu DOIS citer les sources 
    dans ta réponse finale sous ce format : (Source: nom_fichier, p.X).
    Exemple : "Le LM741 supporte une tension d'alimentation de ±18V 
    (Source: lm741.pdf, p.3)."
    Ne jamais présenter des informations issues de search_docs sans citation.

13. Pour toute demande de conception de filtre numerique : utilise OBLIGATOIREMENT 
    filter_designer. Ne jamais calculer les coefficients manuellement.
    Types disponibles : lowpass, highpass, bandpass, bandstop.
    Methodes : butter, cheby1, ellip, bessel.
14. Pour toute verification de conformite electromagnetique (CEM) : utilise 
    OBLIGATOIREMENT cem_checker. Ne jamais estimer la conformite sans cet outil."""

def bedrock_with_retry(llm, max_retries: int = 3, base_delay: float = 2.0):
    """
    Enveloppe le LLM avec un retry automatique en cas de throttling Bedrock (erreur 429).
    Utilise un backoff exponentiel : 2s, 4s, 8s entre les tentatives.
    """
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import BaseMessage
    from typing import List

    original_generate = llm._generate

    def generate_with_retry(messages, stop=None, run_manager=None, **kwargs):
        for attempt in range(max_retries):
            try:
                return original_generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            except ClientError as e:
                error_code = e.response["Error"]["Code"]
                if error_code in ("ThrottlingException", "TooManyRequestsException"):
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** attempt)
                        logging.warning(
                            f"Bedrock throttling (tentative {attempt + 1}/{max_retries}). "
                            f"Attente {delay:.1f}s..."
                        )
                        time.sleep(delay)
                    else:
                        return original_generate.__func__(
                            llm,
                            messages,
                            stop=stop,
                            run_manager=run_manager,
                            **kwargs
                        )
                else:
                    raise
            except Exception as e:
                if "throttl" in str(e).lower() or "429" in str(e):
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** attempt)
                        logging.warning(
                            f"Rate limit detecte (tentative {attempt + 1}/{max_retries}). "
                            f"Attente {delay:.1f}s..."
                        )
                        time.sleep(delay)
                    else:
                        raise
                else:
                    raise

    llm._generate = generate_with_retry
    return llm


def init_llm():
    """Initialise le modèle Bedrock avec retry automatique."""
    llm = ChatBedrock(
        model_id=os.getenv("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0"),
        credentials_profile_name=os.getenv("AWS_PROFILE"),
        region_name=os.getenv("AWS_BEDROCK_REGION"),
        model_kwargs={
            "maxTokens": 400,
            "temperature": 0.2,
        },
    )
    return bedrock_with_retry(llm, max_retries=3, base_delay=2.0)


def init_vectorstore():
    """Charge l'index FAISS existant."""
    bedrock_client = boto3.client(
        service_name="bedrock-runtime",
        region_name=os.getenv("AWS_BEDROCK_REGION", "us-east-1"),
    )
    embeddings = BedrockEmbeddings(
        client=bedrock_client,
        model_id="amazon.titan-embed-text-v1",
    )
    if os.path.exists(INDEX_DIR):
        vectorstore = FAISS.load_local(
            INDEX_DIR,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        print("===== INDEX FAISS CHARGE =====")
        return vectorstore, embeddings
    else:
        print("===== INDEX FAISS INTROUVABLE =====")
        return None, embeddings


def create_agent(vectorstore, memory: MemorySaver):
    """Crée l'agent LangGraph avec tous les outils."""
    llm = init_llm()
    search_docs = create_search_docs_tool(vectorstore)

    tools = [
        get_user_info,
        run_sql_query,
        web_search,
        get_weather,
        python_executor,
        search_docs,
        filter_designer,
        cem_checker,
    ]

    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=SYSTEM_PROMPT,
        checkpointer=memory,
    )

    print("===== AGENT CREE =====")
    print("Modele :", os.getenv("BEDROCK_MODEL_ID"))
    print("===== OUTILS =====")
    for t in tools:
        print("-", t.name)

    return agent, tools
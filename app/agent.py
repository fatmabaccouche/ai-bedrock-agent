import os
import boto3
import time
import logging
from langchain_aws import ChatBedrock, BedrockEmbeddings
from langchain_community.vectorstores import FAISS
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from botocore.exceptions import ClientError

from app.prompts import SYSTEM_PROMPT
from app.tools import (
    get_user_info,
    run_sql_query,
    web_search,
    get_weather,
    create_python_executor_tool,
    create_search_docs_tool,
    create_search_communication_docs_tool,
    create_search_cem_course_docs_tool,
    filter_designer,
    filter_time_response,
    filter_auto_design,
    filter_compare,
    filter_component_values,
    filter_transfer_function_analysis,
    cem_checker,
    cem_sweep_checker,
    etude_compatibilite,
    scpi_sweep_request,
    cem_inductive_coupling,
    modulation_simulator,
    rf_link_budget,
    create_sensor_analyzer_tool,
    create_live_sensor_reading_tool,
    chopper_designer,
    smps_isolated_designer,
    inverter_analyzer,
    rectifier_analyzer,
    reversible_chopper_analyzer,
    smps_bridge_designer,
    three_phase_inverter_analyzer,
    three_phase_rectifier_analyzer,
    scpi_modulation_bench,
)
INDEX_DIR = "faiss_index"
INDEX_DIR_GEMINI = "faiss_index_gemini"
INDEX_DIR_COMMUNICATION = "faiss_index_communication"
INDEX_DIR_COMMUNICATION_GEMINI = "faiss_index_communication_gemini"
INDEX_DIR_CEM_COURSE = "faiss_index_cem_course"
INDEX_DIR_CEM_COURSE_GEMINI = "faiss_index_cem_course_gemini"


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
                        raise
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
    """Initialise le LLM. Bedrock par defaut (fournisseur du cahier des
    charges) ; bascule temporaire vers Gemini via LLM_PROVIDER=gemini tant
    que l'acces Bedrock du compte de stage reste bloque (facturation) --
    a retirer/reinverser des que l'acces Bedrock est retabli."""
    provider = os.getenv("LLM_PROVIDER", "bedrock")

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        # gemini-3.6-flash a un echantillonnage fixe : temperature est
        # accepte sans erreur mais silencieusement ignore par le modele
        # (verifie -- pas suppose -- via un appel reel isole avant ce
        # branchement). Conserve quand meme pour rester coherent avec
        # l'appel Bedrock et pour un futur modele Gemini qui le respecterait.
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL_ID", "gemini-3.6-flash"),
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            max_output_tokens=400,
            temperature=0.2,
        )

    llm = ChatBedrock(
        model_id=os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0"),
        credentials_profile_name=os.getenv("AWS_PROFILE"),
        region_name=os.getenv("AWS_BEDROCK_REGION"),
        model_kwargs={
            "max_tokens": 400,
            "temperature": 0.2,
        },
    )
    return bedrock_with_retry(llm, max_retries=3, base_delay=2.0)


def init_vectorstore():
    """Charge l'index FAISS existant. Bedrock (Titan) par defaut (index
    INDEX_DIR, cahier des charges) ; bascule temporaire vers Gemini via
    EMBEDDINGS_PROVIDER=gemini (index SEPARE INDEX_DIR_GEMINI, ne touche
    jamais l'index Bedrock) tant que l'acces Bedrock reste bloque --
    meme principe que LLM_PROVIDER pour le modele de conversation."""
    provider = os.getenv("EMBEDDINGS_PROVIDER", "bedrock")

    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            model=os.getenv("GEMINI_EMBEDDING_MODEL_ID", "models/gemini-embedding-001"),
            google_api_key=os.getenv("GOOGLE_API_KEY"),
        )
        index_dir = INDEX_DIR_GEMINI
    else:
        bedrock_client = boto3.client(
            service_name="bedrock-runtime",
            region_name=os.getenv("AWS_BEDROCK_REGION", "us-east-1"),
        )
        embeddings = BedrockEmbeddings(
            client=bedrock_client,
            model_id="amazon.titan-embed-text-v1",
        )
        index_dir = INDEX_DIR

    if os.path.exists(index_dir):
        vectorstore = FAISS.load_local(
            index_dir,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        print(f"===== INDEX FAISS CHARGE ({index_dir}) =====")
        return vectorstore, embeddings
    else:
        print(f"===== INDEX FAISS INTROUVABLE ({index_dir}) =====")
        return None, embeddings


def init_communication_vectorstore():
    """Charge l'index FAISS dedie au cours de communication analogique
    (docs/communication/), separe de l'index principal (voir
    index_docs_communication.py / index_docs_communication_gemini.py --
    meme raisonnement que init_vectorstore() : Bedrock Titan par defaut,
    bascule Gemini via EMBEDDINGS_PROVIDER=gemini, index SEPARE dans les
    deux cas pour ne jamais toucher l'index principal ni son propre
    equivalent Bedrock/Gemini."""
    provider = os.getenv("EMBEDDINGS_PROVIDER", "bedrock")

    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            model=os.getenv("GEMINI_EMBEDDING_MODEL_ID", "models/gemini-embedding-001"),
            google_api_key=os.getenv("GOOGLE_API_KEY"),
        )
        index_dir = INDEX_DIR_COMMUNICATION_GEMINI
    else:
        bedrock_client = boto3.client(
            service_name="bedrock-runtime",
            region_name=os.getenv("AWS_BEDROCK_REGION", "us-east-1"),
        )
        embeddings = BedrockEmbeddings(
            client=bedrock_client,
            model_id="amazon.titan-embed-text-v1",
        )
        index_dir = INDEX_DIR_COMMUNICATION

    if os.path.exists(index_dir):
        vectorstore = FAISS.load_local(
            index_dir,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        print(f"===== INDEX FAISS COMMUNICATION CHARGE ({index_dir}) =====")
        return vectorstore
    else:
        print(f"===== INDEX FAISS COMMUNICATION INTROUVABLE ({index_dir}) =====")
        return None


def init_cem_course_vectorstore():
    """Charge l'index FAISS dedie au cours CEM (docs/cem_cours/, fichiers
    .md uniquement -- ignore les PDF de normes/guides TI presents dans le
    meme dossier), separe de l'index principal et de l'index communication
    (voir index_docs_cem_course.py / index_docs_cem_course_gemini.py --
    meme raisonnement que init_communication_vectorstore())."""
    provider = os.getenv("EMBEDDINGS_PROVIDER", "bedrock")

    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            model=os.getenv("GEMINI_EMBEDDING_MODEL_ID", "models/gemini-embedding-001"),
            google_api_key=os.getenv("GOOGLE_API_KEY"),
        )
        index_dir = INDEX_DIR_CEM_COURSE_GEMINI
    else:
        bedrock_client = boto3.client(
            service_name="bedrock-runtime",
            region_name=os.getenv("AWS_BEDROCK_REGION", "us-east-1"),
        )
        embeddings = BedrockEmbeddings(
            client=bedrock_client,
            model_id="amazon.titan-embed-text-v1",
        )
        index_dir = INDEX_DIR_CEM_COURSE

    if os.path.exists(index_dir):
        vectorstore = FAISS.load_local(
            index_dir,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        print(f"===== INDEX FAISS CEM COURSE CHARGE ({index_dir}) =====")
        return vectorstore
    else:
        print(f"===== INDEX FAISS CEM COURSE INTROUVABLE ({index_dir}) =====")
        return None


def create_agent(
    vectorstore,
    memory: MemorySaver,
    sensor_data: dict = None,
    communication_vectorstore=None,
    cem_course_vectorstore=None,
):
    """Crée l'agent LangGraph avec tous les outils."""
    llm = init_llm()
    search_docs = create_search_docs_tool(vectorstore)
    search_communication_docs = create_search_communication_docs_tool(communication_vectorstore)
    search_cem_course_docs = create_search_cem_course_docs_tool(cem_course_vectorstore)
    sensor_data_container = sensor_data if sensor_data is not None else {}
    sensor_data_analyzer = create_sensor_analyzer_tool(sensor_data_container)
    live_sensor_reading = create_live_sensor_reading_tool(sensor_data_container)
    # Espace de noms d'execution isole par session (une instance par appel
    # de create_agent(), donc par session Streamlit) -- voir python_tool.py.
    python_executor = create_python_executor_tool()

    tools = [
        get_user_info,
        run_sql_query,
        web_search,
        get_weather,
        python_executor,
        search_docs,
        search_communication_docs,
        search_cem_course_docs,
        filter_designer,
        filter_time_response,
        filter_auto_design,
        filter_compare,
        filter_component_values,
        filter_transfer_function_analysis,
        cem_checker,
        cem_sweep_checker,
        etude_compatibilite,
        scpi_sweep_request,
        cem_inductive_coupling,
        modulation_simulator,
        rf_link_budget,
        sensor_data_analyzer,
        live_sensor_reading,
        chopper_designer,
        smps_isolated_designer,
        inverter_analyzer,
        rectifier_analyzer,
        reversible_chopper_analyzer,
        smps_bridge_designer,
        three_phase_inverter_analyzer,
        three_phase_rectifier_analyzer,
        scpi_modulation_bench,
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

    return agent, tools, llm

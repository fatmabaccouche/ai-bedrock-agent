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
    python_executor,
    create_search_docs_tool,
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
)
INDEX_DIR = "faiss_index"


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


def create_agent(vectorstore, memory: MemorySaver, sensor_data: dict = None):
    """Crée l'agent LangGraph avec tous les outils."""
    llm = init_llm()
    search_docs = create_search_docs_tool(vectorstore)
    sensor_data_container = sensor_data if sensor_data is not None else {}
    sensor_data_analyzer = create_sensor_analyzer_tool(sensor_data_container)
    live_sensor_reading = create_live_sensor_reading_tool(sensor_data_container)

    tools = [
        get_user_info,
        run_sql_query,
        web_search,
        get_weather,
        python_executor,
        search_docs,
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

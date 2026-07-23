import os
import boto3
from botocore.config import Config
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_aws import BedrockEmbeddings

load_dotenv()

DOCS_DIR = "docs"
INDEX_DIR = "faiss_index"

bedrock_client = boto3.client(
    service_name="bedrock-runtime",
    region_name=os.getenv("AWS_BEDROCK_REGION", "us-east-1"),
    config=Config(
        read_timeout=120,
        connect_timeout=30,
        retries={"max_attempts": 8, "mode": "adaptive"},
    ),
)

embeddings = BedrockEmbeddings(
    client=bedrock_client,
    model_id="amazon.titan-embed-text-v1",
)

print("Chargement des PDFs...")
loader = PyPDFDirectoryLoader(DOCS_DIR, recursive=True)
documents = loader.load()
print(f"{len(documents)} pages chargées depuis {DOCS_DIR}/")

print("Découpage en chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
chunks = splitter.split_documents(documents)
print(f"{len(chunks)} chunks créés.")

print("Création de l'index FAISS avec Amazon Titan Embeddings...")
vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings,
)

os.makedirs(INDEX_DIR, exist_ok=True)
vectorstore.save_local(INDEX_DIR)
print(f"Index FAISS sauvegardé dans {INDEX_DIR}/")
print("Indexation terminée.")
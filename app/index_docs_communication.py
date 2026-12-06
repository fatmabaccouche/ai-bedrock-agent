import os
import boto3
from botocore.config import Config
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_aws import BedrockEmbeddings

load_dotenv()

DOCS_DIR = "docs/communication"
INDEX_DIR = "faiss_index_communication"

# Index separe du corpus principal (docs/) : melanger ce cours avec les
# datasheets et normes CEM diluerait la pertinence de recherche dans les
# deux sens (meme raisonnement que la separation des outils
# power_converters dans leur propre sous-dossier).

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

print("Chargement des fichiers Markdown...")
loader = DirectoryLoader(DOCS_DIR, glob="*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})
raw_documents = loader.load()
print(f"{len(raw_documents)} fichier(s) chargé(s) depuis {DOCS_DIR}/")

# Decoupage en 2 passes : d'abord par en-tete Markdown (pour que chaque
# chunk porte les metadonnees de chapitre/section, utilisees ensuite pour
# une citation lisible "Chapitre X > Section Y" au lieu d'un numero de
# page qui n'existe pas pour du Markdown), puis par taille de caractere
# (chunk_size=1000, chunk_overlap=200 -- meme parametrage que l'index
# principal) pour respecter la meme granularite de recherche.
headers_to_split_on = [
    ("#", "H1"),
    ("##", "H2"),
    ("###", "H3"),
    ("####", "H4"),
]
header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on, strip_headers=False)
char_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

print("Découpage par en-têtes puis par taille...")
header_documents = []
for raw_doc in raw_documents:
    sections = header_splitter.split_text(raw_doc.page_content)
    for section in sections:
        section.metadata["source"] = raw_doc.metadata["source"]
    header_documents.extend(sections)

chunks = char_splitter.split_documents(header_documents)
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

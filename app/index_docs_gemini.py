import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# ==========================================================================
# Construction de l'index FAISS avec Google Gemini Embeddings, EN PARALLELE
# de app/index_docs.py (Bedrock Titan) -- meme perimetre (docs/, memes 6 PDF),
# meme chunking (chunk_size=1000/chunk_overlap=200), mais sauvegarde dans un
# dossier SEPARE (faiss_index_gemini/) pour ne jamais toucher l'index Bedrock
# existant (faiss_index/). Traite par LOTS avec sauvegarde incrementale : si
# le quota embeddings Gemini est atteint en cours de route, la progression
# deja faite n'est pas perdue et ce script peut etre relance pour continuer
# (indexation etalee dans le temps si necessaire).
# ==========================================================================

load_dotenv()

DOCS_DIR = "docs"
INDEX_DIR_GEMINI = "faiss_index_gemini"
BATCH_SIZE = 50
RETRY_DELAY_S = 20
MAX_RETRIES_PER_BATCH = 3

embeddings = GoogleGenerativeAIEmbeddings(
    model=os.getenv("GEMINI_EMBEDDING_MODEL_ID", "models/gemini-embedding-001"),
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

print("Chargement des PDFs...")
loader = PyPDFDirectoryLoader(DOCS_DIR, recursive=True)
documents = loader.load()
print(f"{len(documents)} pages chargées depuis {DOCS_DIR}/")

print("Découpage en chunks...")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(documents)
print(f"{len(chunks)} chunks créés (identique au chunking Bedrock, même périmètre).")

batches = [chunks[i:i + BATCH_SIZE] for i in range(0, len(chunks), BATCH_SIZE)]
print(f"{len(batches)} lots de {BATCH_SIZE} chunks maximum.")

vectorstore = None
start_batch = 0

if os.path.exists(INDEX_DIR_GEMINI):
    print(f"Index partiel existant trouve dans {INDEX_DIR_GEMINI}/ -- reprise en cours...")
    vectorstore = FAISS.load_local(INDEX_DIR_GEMINI, embeddings, allow_dangerous_deserialization=True)
    already_done = vectorstore.index.ntotal
    start_batch = already_done // BATCH_SIZE
    print(f"{already_done} chunks deja indexes, reprise au lot {start_batch}.")

t_start = time.time()
for i in range(start_batch, len(batches)):
    batch = batches[i]
    attempt = 0
    while True:
        try:
            if vectorstore is None:
                vectorstore = FAISS.from_documents(documents=batch, embedding=embeddings)
            else:
                vectorstore.add_documents(batch)
            break
        except Exception as e:
            attempt += 1
            msg = str(e)
            is_quota = "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower()
            print(f"  Lot {i+1}/{len(batches)} : ECHEC (tentative {attempt}) -- {type(e).__name__}: {msg[:200]}")
            if is_quota:
                print(f"  >>> QUOTA EMBEDDINGS ATTEINT au lot {i+1}/{len(batches)} "
                      f"({i * BATCH_SIZE}/{len(chunks)} chunks indexes avant ce lot). "
                      f"Sauvegarde de la progression et arret -- relancer ce script plus tard "
                      f"pour reprendre exactement ou ca s'est arrete.")
                if vectorstore is not None:
                    os.makedirs(INDEX_DIR_GEMINI, exist_ok=True)
                    vectorstore.save_local(INDEX_DIR_GEMINI)
                    print(f"  Progression sauvegardee : {vectorstore.index.ntotal} chunks dans {INDEX_DIR_GEMINI}/")
                raise SystemExit(1)
            if attempt >= MAX_RETRIES_PER_BATCH:
                print(f"  Abandon du lot {i+1} apres {MAX_RETRIES_PER_BATCH} tentatives (erreur non-quota).")
                raise
            time.sleep(RETRY_DELAY_S)

    if (i + 1) % 10 == 0 or (i + 1) == len(batches):
        os.makedirs(INDEX_DIR_GEMINI, exist_ok=True)
        vectorstore.save_local(INDEX_DIR_GEMINI)
        elapsed = time.time() - t_start
        print(f"  Lot {i+1}/{len(batches)} OK -- {vectorstore.index.ntotal} chunks indexes "
              f"({elapsed:.0f}s ecoulees) -- checkpoint sauvegarde.")

print(f"Index FAISS Gemini complet : {vectorstore.index.ntotal} chunks dans {INDEX_DIR_GEMINI}/")
print(f"Temps total : {time.time() - t_start:.0f}s")
print("Indexation Gemini terminee.")

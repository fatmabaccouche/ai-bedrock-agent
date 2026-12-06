import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# ==========================================================================
# Equivalent Gemini Embeddings de app/index_docs_communication.py (Bedrock
# Titan), meme raisonnement que index_docs_gemini.py vis-a-vis de
# index_docs.py : index SEPARE (faiss_index_communication_gemini/), ne
# touche jamais faiss_index_communication/. Traite par lots avec reprise
# incrementale par coherence avec index_docs_gemini.py, meme si le corpus
# communication est petit (quelques dizaines de chunks, largement sous le
# quota gratuit observe -- la reprise ne devrait normalement jamais servir
# ici, mais le pattern est garde pour rester coherent avec le reste du
# projet et rester sur si le cours grandit plus tard).
# ==========================================================================

load_dotenv()

DOCS_DIR = "docs/communication"
INDEX_DIR_GEMINI = "faiss_index_communication_gemini"
BATCH_SIZE = 50
RETRY_DELAY_S = 20
MAX_RETRIES_PER_BATCH = 3

embeddings = GoogleGenerativeAIEmbeddings(
    model=os.getenv("GEMINI_EMBEDDING_MODEL_ID", "models/gemini-embedding-001"),
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

print("Chargement des fichiers Markdown...")
loader = DirectoryLoader(DOCS_DIR, glob="*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})
raw_documents = loader.load()
print(f"{len(raw_documents)} fichier(s) chargé(s) depuis {DOCS_DIR}/")

headers_to_split_on = [("#", "H1"), ("##", "H2"), ("###", "H3"), ("####", "H4")]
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
print(f"{len(chunks)} chunks créés (identique au chunking Bedrock, même périmètre).")

batches = [chunks[i:i + BATCH_SIZE] for i in range(0, len(chunks), BATCH_SIZE)]
print(f"{len(batches)} lot(s) de {BATCH_SIZE} chunks maximum.")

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

    os.makedirs(INDEX_DIR_GEMINI, exist_ok=True)
    vectorstore.save_local(INDEX_DIR_GEMINI)
    elapsed = time.time() - t_start
    print(f"  Lot {i+1}/{len(batches)} OK -- {vectorstore.index.ntotal} chunks indexes ({elapsed:.0f}s ecoulees).")

print(f"Index FAISS Gemini complet : {vectorstore.index.ntotal} chunks dans {INDEX_DIR_GEMINI}/")
print(f"Temps total : {time.time() - t_start:.0f}s")
print("Indexation Gemini terminee.")

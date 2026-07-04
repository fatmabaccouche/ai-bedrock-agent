import os
import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def render_pdf_uploader(vectorstore, INDEX_DIR: str):
    """
    Affiche le widget d'upload PDF dans la sidebar
    et indexe le document dans le vectorstore FAISS existant.
    """

    st.sidebar.markdown("---")
    st.sidebar.title("📄 Ajouter un document")

    uploaded_file = st.sidebar.file_uploader(
        "Uploadez un PDF",
        type=["pdf"],
        key="pdf_uploader"
    )

    if uploaded_file is None:
        return

    if not st.sidebar.button("📥 Indexer ce document", key="index_pdf_button"):
        return

    with st.sidebar.status("Indexation en cours...", expanded=True) as status:
        try:
            # Lecture du PDF
            st.sidebar.write("📖 Lecture du PDF...")
            reader = PdfReader(uploaded_file)
            pages = []

            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    pages.append(Document(
                        page_content=text,
                        metadata={
                            "source": uploaded_file.name,
                            "page": i,
                        }
                    ))

            if not pages:
                st.sidebar.error("❌ Aucun texte extractible dans ce PDF.")
                status.update(label="❌ Échec", state="error")
                return

            st.sidebar.write(f"✅ {len(pages)} pages lues.")

            # Découpage en chunks
            st.sidebar.write("✂️ Découpage en chunks...")
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
            )
            chunks = splitter.split_documents(pages)
            st.sidebar.write(f"✅ {len(chunks)} chunks créés.")

            # Ajout à l'index FAISS existant
            st.sidebar.write("🔢 Calcul des embeddings...")

            if vectorstore is None:
                st.sidebar.error("❌ Index FAISS non disponible.")
                status.update(label="❌ Échec", state="error")
                return

            vectorstore.add_documents(chunks)
            vectorstore.save_local(INDEX_DIR)

            # Mettre à jour le vectorstore en session
            st.session_state.vectorstore = vectorstore

            status.update(label="✅ Document indexé !", state="complete")
            st.sidebar.success(
                f"✅ '{uploaded_file.name}' ajouté avec succès "
                f"({len(chunks)} chunks indexés)."
            )

        except Exception as e:
            status.update(label="❌ Erreur", state="error")
            st.sidebar.error(f"Erreur lors de l'indexation : {e}")
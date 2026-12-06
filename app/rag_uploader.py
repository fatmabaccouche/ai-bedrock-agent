import os
import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def render_pdf_uploader(vectorstore, INDEX_DIR: str):
    """
    Affiche le widget d'upload PDF et indexe le document dans le
    vectorstore FAISS existant. st.xxx (pas st.sidebar.xxx) partout : ce
    composant est destine a etre appele DANS un st.sidebar.expander() (voir
    app/ui/sidebar.py) -- st.sidebar.xxx cible toujours la racine de la
    sidebar, pas le conteneur "with" actif, et ferait fuir ce contenu hors
    de l'accordeon.
    """

    uploaded_file = st.file_uploader(
        "Uploadez un PDF",
        type=["pdf"],
        key="pdf_uploader"
    )

    if uploaded_file is None:
        return

    if not st.button("Indexer ce document", key="index_pdf_button"):
        return

    with st.status("Indexation en cours...", expanded=True) as status:
        try:
            # Lecture du PDF
            st.write("Lecture du PDF...")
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
                st.error(" Aucun texte extractible dans ce PDF.")
                status.update(label=" Échec", state="error")
                return

            st.write(f"✅ {len(pages)} pages lues.")

            # Découpage en chunks
            st.write("Découpage en chunks...")
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
            )
            chunks = splitter.split_documents(pages)
            st.write(f" {len(chunks)} chunks créés.")

            # Ajout à l'index FAISS existant
            st.write("🔢 Calcul des embeddings...")

            if vectorstore is None:
                st.error(" Index FAISS non disponible.")
                status.update(label="Échec", state="error")
                return

            vectorstore.add_documents(chunks)
            vectorstore.save_local(INDEX_DIR)

            # Mettre à jour le vectorstore en session
            st.session_state.vectorstore = vectorstore

            status.update(label="Document indexé !", state="complete")
            st.success(
                f" '{uploaded_file.name}' ajouté avec succès "
                f"({len(chunks)} chunks indexés)."
            )

        except Exception as e:
            status.update(label="Erreur", state="error")
            st.error(f"Erreur lors de l'indexation : {e}")
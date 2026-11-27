"""Serveur MCP exposant l'outil distant `rag_multimodal` via streamable-http."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.messages import HumanMessage
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from mcp.server.fastmcp import FastMCP

from build_sav_data import MANUALS_DIR, ensure_sav_data

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

MCP_HOST = os.getenv("SAV_MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.getenv("SAV_MCP_PORT", "8002"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:3b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHROMA_SAV_DIR = BASE_DIR / "chroma_sav_db"

ensure_sav_data()

mcp = FastMCP(
    name="SAVMultimodalRAG",
    instructions="Serveur MCP SAV publiant l'outil rag_multimodal pour les manuels et figures techniques.",
    host=MCP_HOST,
    port=MCP_PORT,
    streamable_http_path="/mcp",
    stateless_http=True,
)


def _load_figures_index() -> dict:
    idx_path = MANUALS_DIR / "figures_index.json"
    return json.loads(idx_path.read_text(encoding="utf-8"))


def _get_sav_vectorstore() -> Chroma:
    embeddings = OllamaEmbeddings(model=OLLAMA_EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    vs = Chroma(
        collection_name="sav_multimodal_manuals",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_SAV_DIR),
    )
    if not vs.get().get("ids"):
        pdf_docs = PyPDFDirectoryLoader(str(MANUALS_DIR)).load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
        chunks = splitter.split_documents(pdf_docs)

        # Ajout des métadonnées visuelles des figures dans l'index multimodal
        figures = _load_figures_index()
        fig_docs = [
            Document(
                page_content=(
                    f"{fig['figure_label']} ({ref}) - {fig['title']} | "
                    f"Pictogramme : {fig['pictogram']} | {fig['description_visuelle']}"
                ),
                metadata={
                    "source": fig["manual_source"],
                    "figure_ref": ref,
                    "page": 0,
                    "type": "figure",
                },
            )
            for ref, fig in figures.items()
        ]
        vs.add_documents(chunks + fig_docs)
    return vs


@mcp.tool()
def rag_multimodal(question: str, image_ref: str = "") -> str:
    """Recherche dans les manuels PDF et figures d'appareils, puis produit une réponse sourcée."""
    figures = _load_figures_index()
    vs = _get_sav_vectorstore()

    search_query = f"{question} {image_ref}".strip()
    retrieved = vs.similarity_search(search_query, k=4)

    context_blocks: list[str] = []
    sources_used: list[str] = []

    if image_ref and image_ref in figures:
        fig = figures[image_ref]
        context_blocks.append(
            f"[IMAGE JOINTE {image_ref} -> {fig['figure_label']}]\n"
            f"Titre : {fig['title']}\n"
            f"Pictogramme : {fig['pictogram']}\n"
            f"Description visuelle : {fig['description_visuelle']}\n"
            f"Source : {fig['manual_source']}"
        )
        sources_used.append(f"{fig['manual_source']} (image {image_ref})")

    for idx, doc in enumerate(retrieved, 1):
        src = Path(str(doc.metadata.get("source", "manuel"))).name
        page = doc.metadata.get("page", 0)
        context_blocks.append(f"[Extrait {idx} - {src}, page {page}]\n{doc.page_content}")
        sources_used.append(f"{src} (page {page})")

    context_text = "\n\n---\n\n".join(context_blocks)
    llm = ChatOllama(model=OLLAMA_CHAT_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)

    prompt = (
        "Tu es un expert RAG Multimodal du Service Après-Vente.\n"
        "Réponds en français de manière claire, précise et structurée en t'appuyant UNIQUEMENT "
        "sur les extraits du manuel et la description de la figure ci-dessous. "
        "Cite explicitement les sources (manuel, figure et page) et donne la procédure de dépannage.\n\n"
        f"Question client : {question}\n"
        f"Référence photo jointe : {image_ref or 'Aucune'}\n\n"
        f"Éléments documentaires récupérés :\n{context_text}"
    )
    answer = llm.invoke([HumanMessage(content=prompt)]).content
    unique_sources = list(dict.fromkeys(sources_used))
    return f"{answer}\n\nSources : {', '.join(unique_sources)}"


if __name__ == "__main__":
    print(f"Serveur MCP SAV Multimodal démarré sur http://{MCP_HOST}:{MCP_PORT}/mcp")
    mcp.run(transport="streamable-http")


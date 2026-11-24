"""Chatbot Agentic RAG implémenté avec LangGraph (compatible LangGraph Studio & Streamlit)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal, Sequence, TypedDict

from dotenv import load_dotenv
from langchain.messages import AnyMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:3b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

DEFAULT_PDFS_DIR = BASE_DIR.parent / "TP_LANG" / "pdfs"
LOCAL_PDFS_DIR = BASE_DIR / "pdfs"
CHROMA_DIR = BASE_DIR / "chroma_langgraph_db"


class AgenticRAGState(TypedDict):
    """État partagé du graphe Agentic RAG."""

    messages: Annotated[Sequence[AnyMessage], add_messages]


def resolve_pdfs_dir() -> Path:
    """Retourne le dossier contenant les PDFs (local ou partagé avec TP_LANG)."""
    if LOCAL_PDFS_DIR.exists() and any(LOCAL_PDFS_DIR.glob("*.pdf")):
        return LOCAL_PDFS_DIR
    return DEFAULT_PDFS_DIR


def build_langgraph_vectorstore(
    pdfs_dir: Path | None = None,
    persist_dir: Path = CHROMA_DIR,
    embed_model: str = OLLAMA_EMBED_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    rebuild: bool = False,
) -> tuple[Chroma, int, int]:
    """Charge les PDFs et construit ou ouvre le vectorstore Chroma."""
    target_pdfs = pdfs_dir or resolve_pdfs_dir()
    embeddings = OllamaEmbeddings(model=embed_model, base_url=base_url)
    vectorstore = Chroma(
        collection_name="langgraph_agentic_rag",
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    existing_ids = vectorstore.get().get("ids", [])
    if rebuild and existing_ids:
        vectorstore.delete(ids=existing_ids)
        existing_ids = []

    if not existing_ids:
        loader = PyPDFDirectoryLoader(path=str(target_pdfs))
        docs = loader.load()
        if not docs:
            raise ValueError(f"Aucun PDF trouvé dans {target_pdfs}")
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
        chunks = splitter.split_documents(docs)
        vectorstore.add_documents(chunks)
        return vectorstore, len(docs), len(chunks)

    return vectorstore, 0, len(existing_ids)


def create_rag_graph(
    chat_model: str = OLLAMA_CHAT_MODEL,
    embed_model: str = OLLAMA_EMBED_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    pdfs_dir: Path | None = None,
    persist_dir: Path = CHROMA_DIR,
    checkpointer=None,
    vectorstore: Chroma | None = None,
):
    """Construit et compile le graphe LangGraph Agentic RAG."""
    vs = vectorstore
    if vs is None:
        vs, _, _ = build_langgraph_vectorstore(
            pdfs_dir=pdfs_dir,
            persist_dir=persist_dir,
            embed_model=embed_model,
            base_url=base_url,
            rebuild=False,
        )

    retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 5})

    @tool
    def retriever_tool(query: str) -> str:
        """Search local PDF documents (PhD thesis, author, director, jury, TechMaroc guide)."""
        docs = retriever.invoke(query)
        if not docs:
            return "Aucun passage trouvé dans la base documentaire."
        parts = []
        for i, doc in enumerate(docs, 1):
            src = Path(doc.metadata.get("source", "inconnu")).name
            page = doc.metadata.get("page", "?")
            parts.append(f"[{i}] {src} (page {page}):\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)

    tools = [retriever_tool]
    llm = ChatOllama(model=chat_model, base_url=base_url, temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: AgenticRAGState) -> dict:
        messages = list(state["messages"])
        # Détecte si un résultat d'outil vient déjà d'être reçu dans ce tour
        has_tool_this_turn = False
        for m in reversed(messages):
            if getattr(m, "type", None) == "human":
                break
            if isinstance(m, ToolMessage) or getattr(m, "type", None) == "tool":
                has_tool_this_turn = True
                break

        if has_tool_this_turn:
            sys_prompt = (
                "You have received the retrieved PDF passages in the tool output above. "
                "Do NOT call any more tools. Write a clear, accurate final answer in French "
                "based strictly on those passages, citing the source file and page."
            )
            response = llm.invoke([SystemMessage(content=sys_prompt)] + messages)
        else:
            sys_prompt = (
                "You have a local PDF knowledge base containing the user's PhD thesis and TechMaroc guide. "
                "Never ask the user for the thesis title. Always call `retriever_tool` immediately with keywords from the question."
            )
            response = llm_with_tools.invoke([SystemMessage(content=sys_prompt)] + messages)
        return {"messages": [response]}

    def should_continue(state: AgenticRAGState) -> Literal["tools", "end"]:
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return "end"

    workflow = StateGraph(AgenticRAGState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools))
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "end": END},
    )
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=checkpointer)


# Instance exportée pour LangGraph Studio (`langgraph.json` -> `./rag_graph.py:graph`)
graph = create_rag_graph(checkpointer=None)


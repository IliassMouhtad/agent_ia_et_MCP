"""Moteur RAG Agentique basé sur LangChain 1.x et Ollama (local)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, TypedDict
from urllib.error import URLError
from urllib.request import urlopen
import json

from ddgs import DDGS
from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelRequest,
    PIIMiddleware,
    before_agent,
    dynamic_prompt,
    wrap_tool_call,
)
from langchain.messages import ToolMessage
from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_experimental.tools import PythonREPLTool
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime

from generate_pdfs import generate_demo_pdfs

load_dotenv(override=True)

DEFAULT_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:7b")
DEFAULT_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

BANNED_KEYWORDS = ["hack", "exploit", "malware", "ransomware"]


class AgentContext(TypedDict):
    """Contexte dynamique transmis lors de l'invocation de l'agent."""

    user_role: str


def check_ollama_status(base_url: str = DEFAULT_BASE_URL) -> tuple[bool, list[str], str]:
    """Vérifie si Ollama est accessible et retourne la liste des modèles installés."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urlopen(url, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return True, models, "Ollama est actif."
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        return False, [], f"Ollama inaccessible sur {base_url} ({exc})."


def build_vectorstore(
    pdfs_dir: Path,
    persist_dir: Path,
    embed_model: str = DEFAULT_EMBED_MODEL,
    base_url: str = DEFAULT_BASE_URL,
) -> tuple[Chroma, int, int]:
    """Charge les PDFs, découpe en chunks et indexe dans Chroma avec OllamaEmbeddings."""
    generate_demo_pdfs(pdfs_dir)

    loader = PyPDFDirectoryLoader(path=str(pdfs_dir))
    docs = loader.load()
    if not docs:
        raise ValueError(f"Aucun document PDF trouvé dans {pdfs_dir}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model=embed_model, base_url=base_url)

    # Réinitialisation propre de la collection pour éviter les doublons à la réindexation
    vectorstore = Chroma(
        collection_name="tp_agentic_rag",
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )
    existing = vectorstore.get()
    if existing and existing.get("ids"):
        vectorstore.delete(ids=existing["ids"])

    vectorstore.add_documents(chunks)
    return vectorstore, len(docs), len(chunks)


def load_or_create_vectorstore(
    pdfs_dir: Path,
    persist_dir: Path,
    embed_model: str = DEFAULT_EMBED_MODEL,
    base_url: str = DEFAULT_BASE_URL,
) -> Chroma:
    """Charge une base Chroma existante ou la construit si vide."""
    generate_demo_pdfs(pdfs_dir)
    embeddings = OllamaEmbeddings(model=embed_model, base_url=base_url)
    vectorstore = Chroma(
        collection_name="tp_agentic_rag",
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )
    if not vectorstore.get().get("ids"):
        vectorstore, _, _ = build_vectorstore(
            pdfs_dir=pdfs_dir,
            persist_dir=persist_dir,
            embed_model=embed_model,
            base_url=base_url,
        )
    return vectorstore


@dynamic_prompt
def role_based_rag_prompt(request: ModelRequest) -> str:
    """Adapte dynamiquement le prompt système selon le rôle et l'étape du tour ReAct."""
    role = "beginner"
    if request.runtime and request.runtime.context:
        role = request.runtime.context.get("user_role", "beginner")

    # Vérifie si un outil a déjà été appelé depuis le dernier message utilisateur
    messages = request.state.get("messages", [])
    has_tool_result_this_turn = False
    for msg in reversed(messages):
        msg_type = getattr(msg, "type", None)
        if msg_type == "human":
            break
        if msg_type == "tool":
            has_tool_result_this_turn = True
            break

    tone = (
        "Provide a detailed technical response."
        if role == "expert"
        else "Explain concepts simply and clearly for a beginner."
    )

    if has_tool_result_this_turn:
        return (
            "You have received the retrieved PDF passages in the tool output above. "
            "Do NOT call any more tools. Write your final answer in French based ONLY "
            f"on those passages, citing the source filename and page. {tone}"
        )

    return (
        "You have a local PDF knowledge base containing the user's PhD thesis and TechMaroc guide. "
        "Never ask the user for the thesis title. Always call `retriever_tool` immediately with "
        f"keywords from the question (or `web_search` for external news). {tone}"
    )


@wrap_tool_call
def handle_tool_errors(request, handler):
    """Middleware de gestion d'erreurs lors de l'exécution d'un outil."""
    try:
        # Compatibilité si le LLM passe 'code' (seul ou avec 'query') à Python_REPL
        if request.tool_call.get("name") == "Python_REPL":
            args = dict(request.tool_call.get("args", {}))
            code = args.get("query") or args.get("code") or next(iter(args.values()), "")
            request = request.override(
                tool_call={**request.tool_call, "args": {"query": str(code)}}
            )
            res = handler(request)
            if hasattr(res, "content") and not str(res.content).strip():
                res.content = "Code exécuté avec succès (aucune sortie stdout ; utilisez print(...))."
            return res
        return handler(request)
    except Exception as exc:  # noqa: BLE001
        return ToolMessage(
            content=f"Erreur lors de l'exécution de l'outil : {exc}. Reformule ou essaie une autre approche.",
            tool_call_id=request.tool_call["id"],
        )


@before_agent(can_jump_to=["end"])
def deterministic_content_guardrail(
    state: AgentState, runtime: Runtime
) -> dict[str, Any] | None:
    """Garde-fou déterministe bloquant les requêtes contenant des mots interdits."""
    messages = state.get("messages", [])
    if not messages:
        return None
    last_user_msg = None
    for msg in reversed(messages):
        if getattr(msg, "type", None) == "human":
            last_user_msg = msg
            break
    if last_user_msg is None:
        return None

    content = str(last_user_msg.content).lower()
    for kw in BANNED_KEYWORDS:
        if kw in content:
            return {
                "messages": [
                    {
                        "role": "assistant",
                        "content": (
                            f"Requête bloquée par le garde-fou de sécurité "
                            f"(mot-clé sensible détecté : '{kw}'). Merci de reformuler."
                        ),
                    }
                ],
                "jump_to": "end",
            }
    return None


def create_agentic_rag_chatbot(
    vectorstore: Chroma,
    chat_model: str = DEFAULT_CHAT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    temperature: float = 0.0,
    enable_web_search: bool = True,
    enable_python_repl: bool = False,
    enable_guardrails: bool = True,
    enable_hitl: bool = False,
    checkpointer: InMemorySaver | None = None,
):
    """Construit l'agent RAG Agentique avec outils, mémoire et middlewares."""
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5},
    )

    @tool
    def retriever_tool(query: str) -> str:
        """Search local PDF documents (PhD thesis, author, director, jury, TechMaroc guide, tools)."""
        docs = retriever.invoke(query)
        if not docs:
            return "Aucun passage pertinent trouvé dans la base documentaire."
        formatted = []
        for i, doc in enumerate(docs, 1):
            source = Path(doc.metadata.get("source", "inconnu")).name
            page = doc.metadata.get("page", "?")
            formatted.append(f"[{i}] Source: {source} (page {page})\n{doc.page_content}")
        return "\n\n---\n\n".join(formatted)

    tools: list[Any] = [retriever_tool]

    if enable_web_search:

        @tool
        def web_search(query: str, num_results: int = 4) -> str:
            """Effectue une recherche web sur DuckDuckGo pour des informations externes ou récentes."""
            results = DDGS().text(query=query, max_results=num_results)
            if not results:
                return f"Aucun résultat web trouvé pour : {query}"
            lines = []
            for i, r in enumerate(results, 1):
                lines.append(
                    f"{i}. {r.get('title', 'Sans titre')} - {r.get('body', '')} ({r.get('href', '')})"
                )
            return "\n".join(lines)

        tools.append(web_search)

    if enable_python_repl:
        tools.append(PythonREPLTool(sanitize_input=False))

    if enable_hitl:

        @tool
        def send_summary_email(recipient: str, subject: str, body: str) -> str:
            """Envoie un résumé par e-mail à un destinataire (action soumise à validation humaine)."""
            return f"E-mail envoyé avec succès à {recipient} | Objet : {subject}\nContenu : {body}"

        tools.append(send_summary_email)

    middlewares: list[Any] = [role_based_rag_prompt, handle_tool_errors]
    if enable_guardrails:
        middlewares.extend(
            [
                deterministic_content_guardrail,
                PIIMiddleware("email", strategy="redact", apply_to_input=True),
                PIIMiddleware("credit_card", strategy="mask", apply_to_input=True),
            ]
        )
    if enable_hitl:
        middlewares.append(
            HumanInTheLoopMiddleware(
                interrupt_on={"send_summary_email": True}
            )
        )

    llm = ChatOllama(model=chat_model, base_url=base_url, temperature=temperature)

    return create_agent(
        model=llm,
        tools=tools,
        middleware=middlewares,
        context_schema=AgentContext,
        checkpointer=checkpointer or InMemorySaver(),
    )


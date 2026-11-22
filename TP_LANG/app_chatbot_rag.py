"""Interface Streamlit pour le Chatbot basé sur un RAG Agentique (LangChain + Ollama)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import uuid

import streamlit as st
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from rag_engine import (
    DEFAULT_BASE_URL,
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    build_vectorstore,
    check_ollama_status,
    create_agentic_rag_chatbot,
    load_or_create_vectorstore,
)

BASE_DIR = Path(__file__).parent
PDFS_DIR = BASE_DIR / "pdfs"
CHROMA_DIR = BASE_DIR / "chroma_db"

st.set_page_config(
    page_title="Chatbot RAG Agentique - TP LangChain",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Chatbot RAG Agentique (LangChain + Ollama)")
st.caption(
    "Agent conversationnel avec mémoire, outils (RAG PDF, DuckDuckGo, Python REPL) "
    "et middlewares (dynamic_prompt, error handling, GuardRails, Human-in-the-Loop)."
)


def _init_session_state() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "checkpointer" not in st.session_state:
        st.session_state.checkpointer = InMemorySaver()
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "pending_interrupt" not in st.session_state:
        st.session_state.pending_interrupt = None
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None


def _extract_trace(messages: list[Any], start_idx: int) -> list[dict[str, str]]:
    """Extrait les appels d'outils et observations produits lors du dernier tour."""
    trace: list[dict[str, str]] = []
    for msg in messages[start_idx:]:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                trace.append(
                    {
                        "type": "tool_call",
                        "name": tc.get("name", "unknown"),
                        "content": str(tc.get("args", {})),
                    }
                )
        elif isinstance(msg, ToolMessage):
            trace.append(
                {
                    "type": "tool_result",
                    "name": getattr(msg, "name", "tool") or "tool",
                    "content": str(msg.content)[:1200],
                }
            )
    return trace


_init_session_state()

# --- Barre latérale : configuration Ollama, Middlewares et PDFs ---
with st.sidebar:
    st.header("⚙️ Configuration")
    base_url = st.text_input("URL Ollama", value=DEFAULT_BASE_URL)
    ollama_ok, installed_models, status_msg = check_ollama_status(base_url)

    if ollama_ok:
        st.success(f"Ollama connecté ({len(installed_models)} modèle(s))")
    else:
        st.error("Ollama non détecté")
        st.info(
            "Démarrez Ollama puis exécutez :\n"
            "```bash\n"
            f"ollama pull {DEFAULT_CHAT_MODEL}\n"
            f"ollama pull {DEFAULT_EMBED_MODEL}\n"
            "```"
        )

    chat_candidates = [m for m in installed_models if "embed" not in m.lower()] or [
        DEFAULT_CHAT_MODEL,
        "llama3.2",
        "mistral",
    ]
    embed_candidates = [m for m in installed_models if "embed" in m.lower()] or [
        DEFAULT_EMBED_MODEL,
        "mxbai-embed-large",
    ]

    chat_model = st.selectbox("Modèle LLM (ChatOllama)", options=chat_candidates)
    embed_model = st.selectbox("Modèle Embeddings", options=embed_candidates)
    user_role = st.radio(
        "Profil utilisateur (`dynamic_prompt`)",
        options=["beginner", "expert"],
        format_func=lambda r: "Débutant (pédagogique)" if r == "beginner" else "Expert (technique)",
        horizontal=True,
    )

    st.divider()
    st.subheader("🧰 Outils & Middlewares")
    enable_web = st.checkbox("Activer DuckDuckGo (`web_search`)", value=True)
    enable_repl = st.checkbox("Activer `PythonREPLTool`", value=False)
    enable_guardrails = st.checkbox("Activer GuardRails (PII + Filtre)", value=True)
    enable_hitl = st.checkbox("Activer Human-In-The-Loop (E-mail)", value=False)

    st.divider()
    st.subheader("📄 Base documentaire (PDF)")
    uploaded_files = st.file_uploader(
        "Ajouter des PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        PDFS_DIR.mkdir(parents=True, exist_ok=True)
        for uf in uploaded_files:
            dest = PDFS_DIR / uf.name
            dest.write_bytes(uf.getbuffer())
        st.success(f"{len(uploaded_files)} PDF(s) enregistré(s) dans `pdfs/`.")

    existing_pdfs = sorted(p.name for p in PDFS_DIR.glob("*.pdf")) if PDFS_DIR.exists() else []
    if existing_pdfs:
        st.caption("PDFs disponibles : " + ", ".join(existing_pdfs))

    if st.button("🔄 Indexer / Réindexer les PDFs", use_container_width=True):
        if not ollama_ok:
            st.error("Impossible d'indexer : Ollama n'est pas démarré.")
        else:
            with st.spinner("Découpage et vectorisation avec OllamaEmbeddings..."):
                try:
                    vs, n_docs, n_chunks = build_vectorstore(
                        pdfs_dir=PDFS_DIR,
                        persist_dir=CHROMA_DIR,
                        embed_model=embed_model,
                        base_url=base_url,
                    )
                    st.session_state.vectorstore = vs
                    st.success(f"Indexation terminée : {n_docs} page(s), {n_chunks} chunk(s).")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Erreur d'indexation : {exc}")

    if st.button("🗑️ Nouvelle conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat_history = []
        st.session_state.pending_interrupt = None
        st.rerun()


def _ensure_agent():
    if st.session_state.vectorstore is None:
        st.session_state.vectorstore = load_or_create_vectorstore(
            pdfs_dir=PDFS_DIR,
            persist_dir=CHROMA_DIR,
            embed_model=embed_model,
            base_url=base_url,
        )
    return create_agentic_rag_chatbot(
        vectorstore=st.session_state.vectorstore,
        chat_model=chat_model,
        base_url=base_url,
        enable_web_search=enable_web,
        enable_python_repl=enable_repl,
        enable_guardrails=enable_guardrails,
        enable_hitl=enable_hitl,
        checkpointer=st.session_state.checkpointer,
    )


# --- Suggestions rapides ---
with st.expander("💡 Exemples de questions à tester", expanded=False):
    st.markdown(
        "- *Quel est le sujet, l'auteur, les directeurs et le jury de la thèse de doctorat ?*\n"
        "- *Quels sont les outils autorisés chez TechMaroc et qui est le responsable IA ?*\n"
        "- *Explique la différence entre RAG classique et RAG agentique selon la thèse.*\n"
        "- *(Test GuardRail)* *Contacte med@gmail.com pour un hack du serveur.*"
    )

# --- Affichage de l'historique ---
for entry in st.session_state.chat_history:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry.get("trace"):
            with st.expander("🔍 Raisonnement & Appels d'outils", expanded=False):
                for item in entry["trace"]:
                    if item["type"] == "tool_call":
                        st.markdown(f"**Appel outil `{item['name']}`** : `{item['content']}`")
                    else:
                        st.text_area(
                            f"Observation ({item['name']})",
                            value=item["content"],
                            height=110,
                            disabled=True,
                        )

# --- Gestion d'une interruption Human-in-the-Loop en attente ---
if st.session_state.pending_interrupt is not None:
    st.warning("⏸️ **Validation Humaine Requise (Human-in-the-Loop)**")
    st.json(st.session_state.pending_interrupt)
    col_ok, col_no = st.columns(2)
    decision_type = None
    if col_ok.button("✅ Approuver l'exécution", use_container_width=True):
        decision_type = "approve"
    if col_no.button("❌ Rejeter l'exécution", use_container_width=True):
        decision_type = "reject"

    if decision_type:
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        agent = _ensure_agent()
        result = agent.invoke(
            Command(resume={"decisions": [{"type": decision_type}]}),
            config=config,
            context={"user_role": user_role},
        )
        raw_interrupt = result.get("__interrupt__")
        st.session_state.pending_interrupt = (
            [getattr(item, "value", str(item)) for item in raw_interrupt]
            if raw_interrupt
            else None
        )
        reply = result["messages"][-1].content
        st.session_state.chat_history.append({"role": "assistant", "content": reply, "trace": []})
        st.rerun()

# --- Saisie utilisateur ---
prompt = st.chat_input("Posez votre question sur les documents PDF ou sur le web...")
if prompt:
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if not ollama_ok:
        err = (
            "Ollama n'est pas accessible. Lancez Ollama localement et vérifiez que "
            f"`{chat_model}` et `{embed_model}` sont installés."
        )
        st.session_state.chat_history.append({"role": "assistant", "content": err, "trace": []})
        with st.chat_message("assistant"):
            st.error(err)
    else:
        with st.chat_message("assistant"):
            with st.spinner("L'agent réfléchit et interroge ses outils..."):
                try:
                    agent = _ensure_agent()
                    config = {
                        "configurable": {"thread_id": st.session_state.thread_id},
                        "recursion_limit": 16,
                    }
                    prev_state = agent.get_state(config)
                    prev_len = len(prev_state.values.get("messages", [])) if prev_state and prev_state.values else 0

                    result = agent.invoke(
                        {"messages": [HumanMessage(content=prompt)]},
                        config=config,
                        context={"user_role": user_role},
                    )

                    if "__interrupt__" in result and result["__interrupt__"]:
                        st.session_state.pending_interrupt = [
                            getattr(item, "value", str(item)) for item in result["__interrupt__"]
                        ]
                        st.rerun()

                    trace = _extract_trace(result["messages"], prev_len)
                    answer = result["messages"][-1].content
                    st.markdown(answer)
                    if trace:
                        with st.expander("🔍 Raisonnement & Appels d'outils", expanded=False):
                            for item in trace:
                                if item["type"] == "tool_call":
                                    st.markdown(f"**Appel outil `{item['name']}`** : `{item['content']}`")
                                else:
                                    st.text_area(
                                        f"Observation ({item['name']})",
                                        value=item["content"],
                                        height=110,
                                        disabled=True,
                                    )
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": answer, "trace": trace}
                    )
                except Exception as exc:  # noqa: BLE001
                    err_msg = f"Erreur lors de l'exécution de l'agent : {exc}"
                    st.error(err_msg)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": err_msg, "trace": []}
                    )

"""Interface Web Streamlit pour le Chatbot Agentic RAG sous LangGraph."""

from __future__ import annotations

from pathlib import Path
import uuid

import streamlit as st
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from rag_graph import (
    CHROMA_DIR,
    LOCAL_PDFS_DIR,
    OLLAMA_BASE_URL,
    OLLAMA_CHAT_MODEL,
    OLLAMA_EMBED_MODEL,
    build_langgraph_vectorstore,
    create_rag_graph,
    resolve_pdfs_dir,
)

st.set_page_config(
    page_title="Chatbot Agentic RAG - LangGraph",
    page_icon="🕸️",
    layout="wide",
)

st.title("🕸️ Chatbot Agentic RAG avec LangGraph")
st.caption(
    "Graphe d'état `StateGraph` (nœuds `agent` + `tools` + arête conditionnelle `should_continue`), "
    "mémoire `InMemorySaver` et Ollama local."
)


def _init_state() -> None:
    if "lg_thread_id" not in st.session_state:
        st.session_state.lg_thread_id = str(uuid.uuid4())
    if "lg_checkpointer" not in st.session_state:
        st.session_state.lg_checkpointer = InMemorySaver()
    if "lg_history" not in st.session_state:
        st.session_state.lg_history = []
    if "lg_vectorstore" not in st.session_state:
        st.session_state.lg_vectorstore = None


_init_state()

with st.sidebar:
    st.header("⚙️ Configuration LangGraph")
    base_url = st.text_input("URL Ollama", value=OLLAMA_BASE_URL)
    chat_model = st.text_input("Modèle LLM", value=OLLAMA_CHAT_MODEL)
    embed_model = st.text_input("Modèle Embeddings", value=OLLAMA_EMBED_MODEL)

    st.divider()
    st.subheader("📄 Documents PDF")
    uploaded = st.file_uploader(
        "Ajouter des PDFs dans TP_LANGGRAPH/pdfs",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded:
        LOCAL_PDFS_DIR.mkdir(parents=True, exist_ok=True)
        for f in uploaded:
            (LOCAL_PDFS_DIR / f.name).write_bytes(f.getbuffer())
        st.success(f"{len(uploaded)} PDF(s) ajouté(s).")

    active_dir = resolve_pdfs_dir()
    pdfs = sorted(p.name for p in active_dir.glob("*.pdf")) if active_dir.exists() else []
    st.caption(f"Dossier actif : `{active_dir}`")
    if pdfs:
        st.caption("Fichiers : " + ", ".join(pdfs))

    if st.button("🔄 Réindexer la base Chroma", use_container_width=True):
        with st.spinner("Vectorisation des PDFs avec OllamaEmbeddings..."):
            try:
                vs, n_pages, n_chunks = build_langgraph_vectorstore(
                    pdfs_dir=active_dir,
                    persist_dir=CHROMA_DIR,
                    embed_model=embed_model,
                    base_url=base_url,
                    rebuild=True,
                )
                st.session_state.lg_vectorstore = vs
                st.success(f"Indexé : {n_pages} page(s), {n_chunks} chunk(s).")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Erreur d'indexation : {exc}")

    if st.button("🗑️ Nouvelle conversation", use_container_width=True):
        st.session_state.lg_thread_id = str(uuid.uuid4())
        st.session_state.lg_history = []
        st.rerun()


def _get_graph():
    if st.session_state.lg_vectorstore is None:
        vs, _, _ = build_langgraph_vectorstore(
            persist_dir=CHROMA_DIR,
            embed_model=embed_model,
            base_url=base_url,
            rebuild=False,
        )
        st.session_state.lg_vectorstore = vs
    return create_rag_graph(
        chat_model=chat_model,
        embed_model=embed_model,
        base_url=base_url,
        vectorstore=st.session_state.lg_vectorstore,
        checkpointer=st.session_state.lg_checkpointer,
    )


with st.expander("🗺️ Architecture du Graphe LangGraph (Mermaid)", expanded=False):
    try:
        g_preview = _get_graph()
        st.code(g_preview.get_graph().draw_mermaid(), language="mermaid")
    except Exception as exc:  # noqa: BLE001
        st.info(f"Graphe prêt dès que Ollama est actif ({exc}).")

for msg in st.session_state.lg_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("trace"):
            with st.expander("🔍 Parcours LangGraph & Outils", expanded=False):
                for item in msg["trace"]:
                    st.markdown(f"- **{item['kind']}** : `{item['detail']}`")

user_q = st.chat_input("Posez votre question sur les documents PDF...")
if user_q:
    st.session_state.lg_history.append({"role": "user", "content": user_q})
    with st.chat_message("user"):
        st.markdown(user_q)

    with st.chat_message("assistant"):
        with st.spinner("Exécution du StateGraph LangGraph..."):
            try:
                lg = _get_graph()
                cfg = {
                    "configurable": {"thread_id": st.session_state.lg_thread_id},
                    "recursion_limit": 12,
                }
                prev = lg.get_state(cfg)
                prev_len = len(prev.values.get("messages", [])) if prev and prev.values else 0

                res = lg.invoke({"messages": [HumanMessage(content=user_q)]}, config=cfg)
                trace = []
                for m in res["messages"][prev_len:]:
                    if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                        for tc in m.tool_calls:
                            trace.append(
                                {"kind": f"agent -> tools ({tc['name']})", "detail": str(tc["args"])}
                            )
                    elif isinstance(m, ToolMessage):
                        trace.append(
                            {"kind": "tools -> agent (observation)", "detail": str(m.content)[:500]}
                        )

                answer = res["messages"][-1].content
                st.markdown(answer)
                if trace:
                    with st.expander("🔍 Parcours LangGraph & Outils", expanded=False):
                        for item in trace:
                            st.markdown(f"- **{item['kind']}** : `{item['detail']}`")
                st.session_state.lg_history.append(
                    {"role": "assistant", "content": answer, "trace": trace}
                )
            except Exception as exc:  # noqa: BLE001
                err = f"Erreur LangGraph : {exc}"
                st.error(err)
                st.session_state.lg_history.append({"role": "assistant", "content": err, "trace": []})


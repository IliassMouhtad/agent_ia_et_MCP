# Partie B – LangGraph : Bases, Agentic RAG, LangGraph Studio & Streamlit

## Structure
- `tp_langgraph_bases.ipynb` : Partie 1 — Concepts fondamentaux de LangGraph (`StateGraph`, nœuds, arêtes conditionnelles, boucles, agent ReAct avec `ToolNode`, mémoire `InMemorySaver`).
- `rag_graph.py` : Partie 2 — Graphe `AgenticRAGState` (`agent` <-> `tools`) exportant `graph` pour **LangGraph Studio**.
- `langgraph.json` : Configuration de déploiement pour **LangGraph Studio** (`langgraph dev`).
- `app_langgraph_rag.py` : Interface Web **Streamlit** pour le Chatbot Agentic RAG LangGraph.

## Lancer LangGraph Studio
Depuis `TP_LANGGRAPH/` :
```bash
langgraph dev
```
Le serveur LangGraph API démarre sur `http://127.0.0.1:2024` et permet de tester le graphe `agentic_rag` dans LangGraph Studio.

## Lancer le Chatbot Streamlit
Depuis `TP_LANGGRAPH/` :
```bash
streamlit run app_langgraph_rag.py --server.port 8502
```


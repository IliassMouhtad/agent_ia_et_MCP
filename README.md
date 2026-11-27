# Agentic AI, LangChain, LangGraph & MCP

Dépôt regroupant l'ensemble des travaux pratiques et du projet de synthèse autour des **Agents IA**, du **RAG Agentique**, de **LangGraph** et du protocole **MCP (Model Context Protocol)**, exécutés en local avec **Ollama** (`qwen2.5:3b` et `nomic-embed-text`).

## Structure du projet

```text
agent_ia_et_MCP/
├── agentic_ai_with_langchain_V3.ipynb   # Notebook de référence LangChain
├── demo-langgraph.ipynb                 # Notebook de référence LangGraph
├── TP_LANG/                             # Partie A : LangChain (Agents, Tools, Middlewares, RAG Agentique)
├── TP_LANGGRAPH/                        # Partie B : LangGraph (Bases, Agentic RAG, Studio, Streamlit)
├── TP_MCP/                              # Partie C : Serveur MCP streamable-http, Agent LangChain & n8n
└── TP_SYNTHESE_SAV/                     # Partie D : Synthèse SAV Multi-Agents LangGraph + RAG Multimodal MCP
```

---

## Prérequis généraux

1. **Python 3.12+** et installation des dépendances :
   ```bash
   pip install -r TP_LANG/requirements.txt
   ```
2. **Ollama** (modèles locaux) :
   ```bash
   ollama pull qwen2.5:3b
   ollama pull nomic-embed-text
   ```
3. *(Optionnel)* Configurer `TAVILY_API_KEY` dans `TP_LANG/.env` à partir de `TP_LANG/.env.example` pour la recherche Tavily.

---

## Contenu des parties

### A — Partie LangChain (`TP_LANG/`)
- **Notebook complet** : `TP_LANG/tp_langchain.ipynb`
  - Création d'un simple agent (`create_agent` + `ChatOllama`)
  - Mémoire conversationnelle (`InMemorySaver` + `thread_id`)
  - Outils personnalisés (`@tool`) et prédéfinis (**DuckDuckGo**, **Tavily**, **`PythonREPLTool`**)
  - Middlewares : `dynamic_model` (`@wrap_model_call`), `dynamic_prompt` (`@dynamic_prompt`), `tool_error_handling` (`@wrap_tool_call`), `GuardRails` (`PIIMiddleware`, `@before_agent`, `@after_agent`), et `HumanInTheLoopMiddleware`
  - RAG Agentique sur documents PDF locaux (`TP_LANG/pdfs/`) avec Chroma
- **Chatbot Web Streamlit** :
  ```bash
  cd TP_LANG
  streamlit run app_chatbot_rag.py --server.port 8501
  ```

### B — Partie LangGraph (`TP_LANGGRAPH/`)
- **Partie 1 — Bases de LangGraph** : `TP_LANGGRAPH/tp_langgraph_bases.ipynb` (`StateGraph`, nœuds, arêtes conditionnelles, boucles, `ToolNode`, mémoire `InMemorySaver`).
- **Partie 2 — Agentic RAG, LangGraph Studio & Streamlit** :
  - Graphe exporté : `TP_LANGGRAPH/rag_graph.py` + `TP_LANGGRAPH/langgraph.json`
  - **LangGraph Studio** :
    ```bash
    cd TP_LANGGRAPH
    langgraph dev --port 2024
    ```
  - **Interface Streamlit** :
    ```bash
    cd TP_LANGGRAPH
    streamlit run app_langgraph_rag.py --server.port 8502
    ```

### C — Partie MCP (`TP_MCP/`)
- **Serveur MCP (`streamable-http`)** exposant `get_employee_info` et `calculate_annual_bonus` :
  ```bash
  cd TP_MCP
  python mcp_server.py
  ```
- **Test avec MCP Inspector** :
  ```bash
  npx @modelcontextprotocol/inspector
  ```
  *(Transport : `Streamable HTTP`, URL : `http://127.0.0.1:8001/mcp`)*
- **Agent LangChain / LangGraph client MCP** :
  ```bash
  cd TP_MCP
  python mcp_langchain_agent.py
  ```
- **Agent n8n** : workflow prêt à importer dans `TP_MCP/n8n_mcp_workflow.json` (voir `TP_MCP/README.md`).

### D — Travail de synthèse SAV Multi-Agents (`TP_SYNTHESE_SAV/`)
- **Orchestrateur LangGraph** (`TP_SYNTHESE_SAV/sav_orchestrator.py`) routant chaque demande vers un seul agent spécialisé avant de clôturer dès qu'une réponse finale est disponible :
  - `agent_documentaire` (catégorie `documentation`) : consomme l'outil MCP distant `rag_multimodal` (`http://127.0.0.1:8002/mcp`, `TP_SYNTHESE_SAV/mcp_rag_multimodal_server.py`) indexant le manuel PDF `manuel_px200.pdf` et les figures (`img_px200_01.png`, etc.).
  - `agent_garantie` (catégorie `garantie`) : interroge en lecture seule le registre `TP_SYNTHESE_SAV/data/garanties.json` via `consulter_garantie`.
- **Exécution** :
  ```bash
  # Terminal 1 : serveur MCP multimodal
  cd TP_SYNTHESE_SAV
  python mcp_rag_multimodal_server.py

  # Terminal 2 : scénarios de test SAV (img_px200_01 & PX200-0042)
  cd TP_SYNTHESE_SAV
  python sav_orchestrator.py

  # Optionnel : interface Streamlit SAV
  streamlit run app_sav.py --server.port 8503
  ```

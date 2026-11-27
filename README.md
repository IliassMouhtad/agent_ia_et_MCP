# Agentic AI, LangChain, LangGraph & MCP

## 1. Ce que fait le projet

Ce projet met en œuvre une chaîne complète d'applications d'IA agentique exécutées en local avec **Ollama** (`qwen2.5:3b` et `nomic-embed-text`), organisée en quatre parties :

- **Partie A — LangChain (`TP_LANG/`)** : création d'agents avec `create_agent`, gestion de la mémoire conversationnelle (`InMemorySaver`, `thread_id`), intégration d'outils personnalisés (`@tool`) et prédéfinis (**DuckDuckGo**, **Tavily**, **`PythonREPLTool`**), ajout de middlewares (`dynamic_model`, `dynamic_prompt`, `tool_error_handling`, `GuardRails` PII/sécurité, `HumanInTheLoopMiddleware`), et réalisation d'un **chatbot RAG Agentique** avec interface **Streamlit** sur documents PDF locaux.
- **Partie B — LangGraph (`TP_LANGGRAPH/`)** : implémentation des concepts fondamentaux de LangGraph (`StateGraph`, nœuds, arêtes conditionnelles, boucles, `ToolNode`, mémoire) puis d'un **chatbot Agentic RAG** déployable avec **LangGraph Studio** et accessible via **Streamlit**.
- **Partie C — MCP (`TP_MCP/`)** : exposition d'outils via un serveur **MCP** utilisant le transport **`streamable-http`** (`get_employee_info`, `calculate_annual_bonus`), consommation par un agent **LangChain/LangGraph** (`MultiServerMCPClient`), test avec `@modelcontextprotocol/inspector` et intégration dans un workflow **n8n**.
- **Partie D — Travail de synthèse SAV (`TP_SYNTHESE_SAV/`)** : système multi-agents orchestré par **LangGraph** pour le service après-vente d'un distributeur d'appareils électroniques :
  - L'orchestrateur classe chaque demande en une seule catégorie (`documentation` ou `garantie`), délègue à l'agent spécialisé, puis termine dès réception de la réponse finale.
  - `agent_documentaire` interroge à distance l'outil **`rag_multimodal`** publié par un serveur MCP (`streamable-http`) pour analyser manuels PDF et figures (ex. voyant clignotant `PX-200`, référence `img_px200_01`) et fournir une réponse sourcée.
  - `agent_garantie` interroge un registre local en lecture seule via **`consulter_garantie`** (ex. numéro de série `PX200-0042`).

---

## 2. Structure du projet

```text
agent_ia_et_MCP/
├── README.md
├── .gitignore
├── agentic_ai_with_langchain_V3.ipynb     # Notebook de référence LangChain
├── demo-langgraph.ipynb                   # Notebook de référence LangGraph
│
├── TP_LANG/                               # Partie A : LangChain & Chatbot RAG Agentique
│   ├── tp_langchain.ipynb                 # Notebook complet (agent, mémoire, tools, middlewares, RAG)
│   ├── rag_engine.py                      # Indexation Chroma + construction de l'agent RAG
│   ├── app_chatbot_rag.py                 # Interface Web Streamlit
│   ├── generate_pdfs.py                   # Générateur des PDFs de démonstration
│   ├── pdfs/                              # Documents PDF (thèse IA agentique, guide TechMaroc)
│   ├── requirements.txt
│   ├── .env.example
│   └── README.md
│
├── TP_LANGGRAPH/                          # Partie B : LangGraph, Studio & Streamlit
│   ├── tp_langgraph_bases.ipynb           # Notebook des bases LangGraph
│   ├── rag_graph.py                       # Graphe Agentic RAG exporté pour LangGraph Studio
│   ├── langgraph.json                     # Configuration LangGraph Studio
│   ├── app_langgraph_rag.py               # Interface Web Streamlit
│   └── README.md
│
├── TP_MCP/                                # Partie C : Serveur & Clients MCP (streamable-http)
│   ├── mcp_server.py                      # Serveur FastMCP (streamable-http, 2 tools)
│   ├── mcp_langchain_agent.py             # Agent LangChain/LangGraph connecté au serveur MCP
│   ├── n8n_mcp_workflow.json              # Workflow n8n (AI Agent + Ollama + MCP Client Tool)
│   └── README.md
│
└── TP_SYNTHESE_SAV/                       # Partie D : Orchestrateur SAV & RAG Multimodal MCP
    ├── build_sav_data.py                  # Génération du manuel PX-200, figures PNG et registre JSON
    ├── manuals/                           # manuel_px200.pdf, figures_index.json, figures/*.png
    ├── data/garanties.json                # Registre des garanties en lecture seule
    ├── mcp_rag_multimodal_server.py       # Serveur MCP exposant rag_multimodal
    ├── sav_orchestrator.py                # Orchestrateur LangGraph (agent_documentaire / agent_garantie)
    ├── app_sav.py                         # Interface Web Streamlit SAV
    ├── langgraph.json                     # Configuration LangGraph Studio
    └── README.md
```

---

## 3. Ce qui est retenu après la réalisation

- **Capacité de *tool calling* des modèles locaux** : sur une machine CPU avec 8 Go de RAM, `qwen2.5:1.5b` est trop limité pour déclencher de façon fiable les appels d'outils sur des requêtes en français, alors que **`qwen2.5:3b`** (combiné à `nomic-embed-text` pour les embeddings) assure un bon compromis entre consommation mémoire et fiabilité du *tool calling*.
- **Prompt dynamique sensible à l'état (`@dynamic_prompt`)** : imposer systématiquement l'appel à `retriever_tool` dans le prompt système provoque des boucles infinies ReAct avec de petits modèles ; adapter le prompt selon l'état du tour (appel d'outil avant `ToolMessage`, puis synthèse directe sans outil après `ToolMessage`) et fixer un `recursion_limit` supprime ces boucles.
- **Compatibilité des schémas d'outils (`@wrap_tool_call`)** : les petits modèles peuvent passer un mauvais nom d'argument (ex. `code` au lieu de `query` pour `PythonREPLTool`) ou générer un code sans `print(...)` ; un middleware `@wrap_tool_call` qui normalise les arguments et gère les sorties vides rend l'exécution robuste.
- **Sécurité et contrôle humain par middlewares** : `PIIMiddleware` (masquage/rédaction des données sensibles), les garde-fous `@before_agent` / `@after_agent` et `HumanInTheLoopMiddleware` (`__interrupt__` + `Command(resume=...)`) s'intègrent proprement sans modifier la logique métier des outils.
- **Séparation claire entre orchestration et exposition d'outils via MCP** : l'architecture **LangGraph + MCP (`streamable-http`)** permet de découpler l'orchestrateur (`sav_orchestrator.py`) des capacités spécialisées (`rag_multimodal` distant sur serveur MCP réutilisable aussi dans LangChain et n8n, face à `consulter_garantie` local en lecture seule).

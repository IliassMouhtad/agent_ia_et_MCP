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

- **Différence entre LLM statique et Agent (pattern ReAct)** : un agent ne se limite pas à générer du texte ; il raisonne par itérations (*Reasoning → Action → Observation*), choisit ses outils dynamiquement et s'appuie sur des résultats vérifiés avant de formuler sa réponse.
- **Importance de la mémoire et de la persistance** : sans gestionnaire d'état (*checkpointer*) et identifiant de session (`thread_id`), chaque interaction reste isolée ; la séparation des sessions permet de maintenir le contexte conversationnel et de reprendre une exécution interrompue.
- **Séparation des responsabilités par middlewares** : les préoccupations transversales (sélection dynamique du modèle, adaptation du prompt au profil ou à l'état, gestion des erreurs d'outils, filtrage des données sensibles/PII et validation humaine *Human-in-the-Loop*) s'ajoutent de manière modulaire sans alourdir la logique métier des agents.
- **Supériorité du RAG Agentique sur le RAG classique** : au lieu d'une recherche vectorielle fixe systématique, l'agent décide quand interroger la base documentaire, comment reformuler sa requête et comment combiner plusieurs sources (documents locaux, recherche web, exécution de code ou données multimodales).
- **Contrôle de flux explicite avec LangGraph** : modéliser les workflows sous forme de graphe d'états (`StateGraph`, nœuds spécialisés, arêtes conditionnelles et boucles) garantit un routage déterministe, une traçabilité claire et une orchestration multi-agents maîtrisée.
- **Standardisation et réutilisabilité via MCP** : exposer des capacités via le protocole MCP (`streamable-http`) découple l'implémentation des outils de leurs consommateurs, permettant à un même serveur d'être utilisé aussi bien par des agents LangChain/LangGraph que par des outils d'automatisation comme n8n.
- **Impact du choix du modèle en local** : en exécution locale, la taille du modèle influence directement la fiabilité du *tool calling* et le respect des schémas d'arguments, ce qui nécessite des prompts précis, une gestion robuste des erreurs et des garde-fous adaptés aux ressources matérielles disponibles.

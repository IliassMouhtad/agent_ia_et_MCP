# TP LangChain : Agents, Outils, Middlewares et Chatbot RAG Agentique (Ollama)

Ce dossier regroupe les travaux pratiques de la **Partie A – LangChain**, en utilisant **Ollama** en local (LLM + Embeddings).

## Structure du dossier

- `tp_langchain.ipynb` : Notebook complet couvrant étape par étape :
  1. Création d'un simple agent avec `create_agent` (`ChatOllama`)
  2. Ajout de la mémoire conversationnelle (`InMemorySaver`, `thread_id`)
  3. Création et intégration de tools personnalisés (`@tool`)
  4. Utilisation de tools prédéfinis : **DuckDuckGo** (`ddgs`), **Tavily** (`langchain_tavily`), **PythonREPLTool** (`langchain_experimental`)
  5. Ajout de middlewares : `dynamic_model`, `dynamic_prompt`, `tool_error_handling`, `GuardRails` (`PIIMiddleware`, `@before_agent`, `@after_agent`) et `HumanInTheLoopMiddleware`
  6. Chatbot basé sur un **RAG Agentique** (console + Streamlit)
- `rag_engine.py` : Module Python réutilisable pour l'indexation PDF (`PyPDFDirectoryLoader` + `Chroma` + `OllamaEmbeddings`) et la construction de l'agent RAG.
- `app_chatbot_rag.py` : Interface Web **Streamlit** pour le Chatbot RAG Agentique (upload de PDFs, choix du modèle Ollama, profil `beginner`/`expert`, GuardRails, DuckDuckGo, PythonREPL, Human-in-the-Loop).
- `generate_pdfs.py` : Générateur des deux PDFs de démonstration dans `pdfs/`.
- `pdfs/` : Documents PDF indexés par le RAG Agentique (`these_ia_agentique.pdf`, `guide_entreprise_ia.pdf`).

## Prérequis

1. **Installer et démarrer Ollama** : https://ollama.com/
2. **Télécharger les modèles locaux recommandés** :
   ```bash
   ollama pull qwen2.5:7b
   ollama pull nomic-embed-text
   ```
   *(Optionnel pour `dynamic_model` avec un second modèle plus puissant : `ollama pull qwen2.5:14b` ou `ollama pull llama3.2`)*
3. **Configurer `.env`** (optionnel, notamment pour `TAVILY_API_KEY`) :
   ```bash
   copy .env.example .env
   ```
4. **Installer les dépendances** (déjà installées dans l'environnement Python principal) :
   ```bash
   pip install -r requirements.txt
   ```

## Lancer le Chatbot RAG Agentique (Streamlit)

Depuis le dossier `TP_LANG` :
```bash
streamlit run app_chatbot_rag.py
```


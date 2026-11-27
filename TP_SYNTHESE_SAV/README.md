# Partie D – Travail de Synthèse : SAV Multi-Agents (LangGraph + RAG Multimodal MCP)

## Architecture
- **Orchestrateur LangGraph** (`sav_orchestrator.py`) : classe la demande en `documentation` ou `garantie`, délègue à `agent_documentaire` ou `agent_garantie`, puis termine dès réception de `reponse_finale`.
- **`agent_documentaire`** : appelle l'outil MCP distant `rag_multimodal` (`streamable-http` sur `http://127.0.0.1:8002/mcp`) publié par `mcp_rag_multimodal_server.py`, qui recherche dans le manuel PDF (`manuals/manuel_px200.pdf`) et les figures (`manuals/figures/img_px200_01.png`, etc.).
- **`agent_garantie`** : interroge en lecture seule le registre `data/garanties.json` via l'outil local `consulter_garantie`.

## Démarrage
1. Lancer le serveur MCP Multimodal (terminal 1) :
   ```bash
   cd TP_SYNTHESE_SAV
   python mcp_rag_multimodal_server.py
   ```
2. Exécuter les 2 scénarios de test (terminal 2) :
   ```bash
   cd TP_SYNTHESE_SAV
   python sav_orchestrator.py
   ```
3. *(Optionnel)* Lancer l'interface Streamlit :
   ```bash
   streamlit run app_sav.py --server.port 8503
   ```
4. *(Optionnel)* Tester dans LangGraph Studio :
   ```bash
   langgraph dev
   ```


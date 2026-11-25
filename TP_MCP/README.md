# Partie C – MCP (Model Context Protocol) avec Streamable HTTP

## 1. Démarrer le serveur MCP (2 tools)
Depuis `TP_MCP/` :
```bash
python mcp_server.py
```
Le serveur expose en `streamable-http` sur `http://127.0.0.1:8001/mcp` :
- `get_employee_info(name)`
- `calculate_annual_bonus(salary, seniority_years)`

## 2. Tester avec `@modelcontextprotocol/inspector`
Dans un autre terminal :
```bash
npx @modelcontextprotocol/inspector
```
Dans l'interface Web de l'Inspector :
- **Transport Type** : `Streamable HTTP`
- **URL** : `http://127.0.0.1:8001/mcp`
- Cliquer sur **Connect** -> **List Tools** -> tester `get_employee_info` et `calculate_annual_bonus`.

## 3. Tester avec l'agent LangChain/LangGraph (`streamable-http`)
```bash
python mcp_langchain_agent.py
```

## 4. Agent n8n utilisant le serveur MCP (`streamable-http`)
1. Démarrer n8n via Docker (ou Node `npx n8n`) :
   ```bash
   docker run -it --rm --name n8n -p 5678:5678 -v n8n_data:/home/node/.n8n n8nio/n8n
   ```
   *(Si le serveur MCP tourne sur l'hôte Windows, lancer `mcp_server.py` avec `MCP_HOST=0.0.0.0` afin que Docker atteigne `http://host.docker.internal:8001/mcp`.)*
2. Ouvrir http://localhost:5678 et importer `n8n_mcp_workflow.json`.
3. Configurer les credentials **Ollama** sur `http://host.docker.internal:11434` (modèle `qwen2.5:3b`) et cliquer sur **Open chat**.


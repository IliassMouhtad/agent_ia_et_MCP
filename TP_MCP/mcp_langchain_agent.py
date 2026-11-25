"""Agent LangChain / LangGraph consommant le serveur MCP via streamable-http."""

from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama

load_dotenv(override=True)

MCP_URL = os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8001/mcp")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:3b")


async def run_mcp_agent(question: str) -> str:
    """Se connecte au serveur MCP streamable-http, charge ses outils et exécute l'agent."""
    client = MultiServerMCPClient(
        {
            "enterprise_tools": {
                "transport": "streamable_http",
                "url": MCP_URL,
            }
        }
    )
    tools = await client.get_tools()
    print("Outils MCP découverts :", [t.name for t in tools])

    llm = ChatOllama(model=OLLAMA_CHAT_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "Tu es un assistant RH. Appelle d'abord get_employee_info, puis appelle "
            "calculate_annual_bonus avec le salaire et l'ancienneté obtenus, et donne enfin "
            "la réponse complète en français."
        ),
    )
    result = await agent.ainvoke({"messages": [HumanMessage(content=question)]})
    return str(result["messages"][-1].content)


if __name__ == "__main__":
    q = "Donne les informations de Salma puis calcule sa prime annuelle."
    print("Question :", q)
    answer = asyncio.run(run_mcp_agent(q))
    print("\nRéponse de l'agent MCP :\n", answer)

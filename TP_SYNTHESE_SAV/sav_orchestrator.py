"""Orchestrateur SAV Multi-Agents LangGraph : agent_documentaire (MCP) & agent_garantie (local)."""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import AIMessage, AnyMessage, HumanMessage
from langchain.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from build_sav_data import DATA_DIR, ensure_sav_data

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:3b")
SAV_MCP_URL = os.getenv("SAV_MCP_URL", "http://127.0.0.1:8002/mcp")

ensure_sav_data()


class SAVState(TypedDict, total=False):
    """État partagé de l'orchestrateur SAV."""

    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    image_ref: str
    categorie: Literal["documentation", "garantie"]
    agent_utilise: Literal["agent_documentaire", "agent_garantie"]
    reponse_finale: str


@tool
def consulter_garantie(numero_serie: str) -> dict:
    """Interroge le registre en lecture seule des garanties à partir du numéro de série."""
    registry_path = DATA_DIR / "garanties.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    key = numero_serie.strip().upper()
    if key in registry:
        return {"trouve": True, **registry[key]}
    return {
        "trouve": False,
        "numero_serie": key,
        "statut": "INCONNU",
        "message": f"Aucun appareil enregistré sous le numéro de série {key}.",
    }


def _classify_request(question: str, image_ref: str) -> Literal["documentation", "garantie"]:
    """Classe la demande SAV en exactement une catégorie ('documentation' ou 'garantie')."""
    llm = ChatOllama(model=OLLAMA_CHAT_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)
    classifier_prompt = (
        "Classe cette demande SAV dans EXACTEMENT une catégorie : 'garantie' ou 'documentation'.\n"
        "- 'garantie' : vérification de garantie, numéro de série, date d'achat, couverture.\n"
        "- 'documentation' : dépannage, voyant, pictogramme, photo, erreur, manuel.\n"
        "Réponds par un seul mot : garantie OU documentation.\n\n"
        f"Demande : {question}\nPhoto jointe : {image_ref or 'Aucune'}"
    )
    raw = str(llm.invoke([HumanMessage(content=classifier_prompt)]).content).strip().lower()
    if "garantie" in raw and "documentation" not in raw:
        return "garantie"
    if "documentation" in raw and "garantie" not in raw:
        return "documentation"
    # Filet de sécurité déterministe si le petit modèle hésite
    q_low = question.lower()
    if "garantie" in q_low or re.search(r"\b[A-Z]{2,}\d+-\d+\b", question):
        return "garantie"
    return "documentation"


def orchestrator_node(state: SAVState) -> dict:
    """Analyse la demande initiale ou termine l'exécution dès qu'une réponse finale est prête."""
    if state.get("reponse_finale"):
        return {}

    question = state.get("question", "")
    if not question and state.get("messages"):
        question = str(state["messages"][-1].content)
    image_ref = state.get("image_ref", "")

    categorie = _classify_request(question, image_ref)
    return {
        "question": question,
        "categorie": categorie,
    }


def route_from_orchestrator(
    state: SAVState,
) -> Literal["agent_documentaire", "agent_garantie", "end"]:
    """Route vers l'agent spécialisé ou termine dès que reponse_finale est disponible."""
    if state.get("reponse_finale"):
        return "end"
    return "agent_garantie" if state.get("categorie") == "garantie" else "agent_documentaire"


async def agent_documentaire_node(state: SAVState) -> dict:
    """Agent documentaire appelant l'outil distant `rag_multimodal` via MCP streamable-http."""
    question = state.get("question", "")
    image_ref = state.get("image_ref", "")

    client = MultiServerMCPClient(
        {
            "sav_multimodal_mcp": {
                "transport": "streamable_http",
                "url": SAV_MCP_URL,
            }
        }
    )
    mcp_tools = await client.get_tools()
    llm = ChatOllama(model=OLLAMA_CHAT_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)

    doc_agent = create_agent(
        model=llm,
        tools=mcp_tools,
        system_prompt=(
            "You are agent_documentaire. Call `rag_multimodal` with question and image_ref, "
            "then return the sourced French answer directly."
        ),
    )
    prompt = f"Question : {question}\nRéférence image : {image_ref or 'Aucune'}"
    res = await doc_agent.ainvoke({"messages": [HumanMessage(content=prompt)]})

    # Si un petit modèle omet l'appel d'outil, invocation directe du tool MCP découvert
    tool_called = any(getattr(m, "type", None) == "tool" for m in res["messages"])
    if not tool_called and mcp_tools:
        rag_tool = next((t for t in mcp_tools if t.name == "rag_multimodal"), mcp_tools[0])
        final_text = await rag_tool.ainvoke({"question": question, "image_ref": image_ref})
    else:
        final_text = str(res["messages"][-1].content)

    return {
        "agent_utilise": "agent_documentaire",
        "reponse_finale": str(final_text),
        "messages": [AIMessage(content=str(final_text))],
    }


def agent_garantie_node(state: SAVState) -> dict:
    """Agent garantie utilisant l'outil local en lecture seule `consulter_garantie`."""
    question = state.get("question", "")
    llm = ChatOllama(model=OLLAMA_CHAT_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)

    garantie_agent = create_agent(
        model=llm,
        tools=[consulter_garantie],
        system_prompt=(
            "You are agent_garantie. Call `consulter_garantie` with the serial number "
            "from the user's question, then write a clear French answer."
        ),
    )
    res = garantie_agent.invoke({"messages": [HumanMessage(content=question)]})

    tool_called = any(getattr(m, "type", None) == "tool" for m in res["messages"])
    if not tool_called:
        match = re.search(r"\b[A-Z]{2,}\d+-\d+\b", question.upper())
        sn = match.group(0) if match else ""
        info = consulter_garantie.invoke({"numero_serie": sn})
        if info.get("trouve"):
            final_text = (
                f"Votre appareil **{info['modele']}** (numéro de série `{info['numero_serie']}`) "
                f"est actuellement **{info['statut']}** "
                f"(achat le {info['date_achat']}, fin de garantie le {info['fin_garantie']}). "
                f"Couverture : {info['couverture']}."
            )
        else:
            final_text = info.get("message", "Numéro de série introuvable dans le registre.")
    else:
        final_text = str(res["messages"][-1].content)

    return {
        "agent_utilise": "agent_garantie",
        "reponse_finale": final_text,
        "messages": [AIMessage(content=final_text)],
    }


def build_sav_graph():
    """Construit et compile le graphe orchestrateur SAV LangGraph."""
    workflow = StateGraph(SAVState)
    workflow.add_node("orchestrateur", orchestrator_node)
    workflow.add_node("agent_documentaire", agent_documentaire_node)
    workflow.add_node("agent_garantie", agent_garantie_node)

    workflow.add_edge(START, "orchestrateur")
    workflow.add_conditional_edges(
        "orchestrateur",
        route_from_orchestrator,
        {
            "agent_documentaire": "agent_documentaire",
            "agent_garantie": "agent_garantie",
            "end": END,
        },
    )
    # Chaque agent spécialisé rend la main à l'orchestrateur
    workflow.add_edge("agent_documentaire", "orchestrateur")
    workflow.add_edge("agent_garantie", "orchestrateur")

    return workflow.compile()


graph = build_sav_graph()


async def run_sav_examples() -> None:
    ex1 = await graph.ainvoke(
        {
            "question": (
                "Mon imprimante PX-200 affiche un voyant clignotant. "
                "Que signifie le pictogramme sur la photo jointe ?"
            ),
            "image_ref": "img_px200_01",
            "messages": [
                HumanMessage(
                    content=(
                        "Mon imprimante PX-200 affiche un voyant clignotant. "
                        "Que signifie le pictogramme sur la photo jointe ?"
                    )
                )
            ],
        }
    )
    print("=== EXEMPLE 1 : Assistance documentaire ===")
    print("Catégorie :", ex1.get("categorie"), "| Agent :", ex1.get("agent_utilise"))
    print("Réponse :\n", ex1.get("reponse_finale"), "\n")

    ex2 = await graph.ainvoke(
        {
            "question": "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042.",
            "image_ref": "",
            "messages": [
                HumanMessage(
                    content="Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042."
                )
            ],
        }
    )
    print("=== EXEMPLE 2 : Vérification de garantie ===")
    print("Catégorie :", ex2.get("categorie"), "| Agent :", ex2.get("agent_utilise"))
    print("Réponse :\n", ex2.get("reponse_finale"))


if __name__ == "__main__":
    asyncio.run(run_sav_examples())


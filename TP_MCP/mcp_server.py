"""Serveur MCP exposant deux outils via le protocole streamable-http."""

from __future__ import annotations

import os
from mcp.server.fastmcp import FastMCP

MCP_HOST = os.getenv("MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.getenv("MCP_PORT", "8001"))

mcp = FastMCP(
    name="EnterpriseToolsMCP",
    instructions="Serveur MCP exposant les outils RH (get_employee_info et calculate_annual_bonus).",
    host=MCP_HOST,
    port=MCP_PORT,
    streamable_http_path="/mcp",
    stateless_http=True,
)

EMPLOYEES = {
    "mohamed": {
        "name": "Mohamed Youssfi",
        "role": "Professeur / Architecte IA",
        "department": "Informatique & IA",
        "salary": 18000,
        "seniority_years": 12,
    },
    "salma": {
        "name": "Salma Berrada",
        "role": "Directrice Technique (CTO)",
        "department": "Ingénierie",
        "salary": 25000,
        "seniority_years": 7,
    },
    "yassine": {
        "name": "Yassine El Amrani",
        "role": "Ingénieur LangGraph & MCP",
        "department": "IA Agentique",
        "salary": 15000,
        "seniority_years": 4,
    },
}


@mcp.tool()
def get_employee_info(name: str) -> dict:
    """Retourne les informations d'un employé (poste, département, salaire, ancienneté)."""
    key = name.strip().lower()
    for emp_key, data in EMPLOYEES.items():
        if emp_key in key or key in data["name"].lower():
            return {"found": True, **data}
    return {
        "found": False,
        "name": name,
        "role": "Employé non répertorié",
        "salary": 12000,
        "seniority_years": 2,
    }


@mcp.tool()
def calculate_annual_bonus(salary: float, seniority_years: int) -> dict:
    """Calcule la prime annuelle d'un employé à partir de son salaire mensuel et de son ancienneté."""
    rate = 0.25 if seniority_years >= 10 else 0.15 if seniority_years >= 5 else 0.10
    bonus = round(salary * 12 * rate, 2)
    return {
        "monthly_salary": salary,
        "seniority_years": seniority_years,
        "bonus_rate": rate,
        "annual_bonus": bonus,
    }


if __name__ == "__main__":
    print(f"Serveur MCP streamable-http prêt sur http://{MCP_HOST}:{MCP_PORT}/mcp")
    mcp.run(transport="streamable-http")


"""Génère des documents PDF de démonstration pour le TP Agentic RAG."""

from pathlib import Path
from fpdf import FPDF


def _create_pdf(output_path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Titre principal
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 10, title)
    pdf.ln(4)

    for heading, body in sections:
        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(0, 8, heading)
        pdf.ln(1)
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, body)
        pdf.ln(4)

    pdf.output(str(output_path))


def generate_demo_pdfs(pdfs_dir: Path) -> list[Path]:
    """Crée les PDF de démonstration s'ils n'existent pas déjà."""
    pdfs_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    thesis_pdf = pdfs_dir / "these_ia_agentique.pdf"
    if not thesis_pdf.exists():
        _create_pdf(
            thesis_pdf,
            "Thèse de Doctorat : Architectures Multi-Agents et RAG Agentique pour les Systèmes Distribués",
            [
                (
                    "Informations Générales",
                    "Auteur : Amine Benali\n"
                    "Établissement : ENSET Mohammedia, Université Hassan II de Casablanca\n"
                    "Laboratoire : Systèmes Intelligents, Distribués et Génie Logiciel (SIDGL)\n"
                    "Année de soutenance : 2025\n"
                    "Directeur de thèse : Pr. Mohamed Youssfi\n"
                    "Co-directeur de thèse : Pr. Sara El Idrissi\n"
                    "Membres du jury : Pr. Khalid Mansouri (Président), Pr. Nadia Tazi (Rapporteur), "
                    "Pr. Omar Bouzid (Rapporteur), Pr. Youssef Chraibi (Examinateur).",
                ),
                (
                    "Résumé de la Thèse",
                    "Cette thèse étudie la conception d'agents intelligents autonomes basés sur le pattern ReAct "
                    "(Reasoning and Acting) et la génération augmentée par récupération agentique (Agentic RAG). "
                    "Contrairement au RAG classique à passage unique, l'Agentic RAG permet à un LLM de décider "
                    "dynamiquement s'il doit interroger une base vectorielle locale, reformuler sa requête, "
                    "combiner plusieurs outils (recherche sémantique, recherche web, exécution Python) ou "
                    "solliciter une validation humaine (Human-in-the-Loop).",
                ),
                (
                    "Chapitre 1 : Du RAG Classique au RAG Agentique",
                    "Le RAG naïf exécute une recherche par similarité fixe avant de générer une réponse. "
                    "Ses limites apparaissent sur les questions multi-sauts, les requêtes ambiguës ou les "
                    "informations absentes du corpus. Le RAG Agentique résout ces problèmes via un agent "
                    "doté d'outils de récupération (retriever_tool), d'une mémoire conversationnelle "
                    "(checkpointer) et de garde-fous (guardrails).",
                ),
                (
                    "Chapitre 2 : Middlewares et Sécurité des Agents",
                    "L'architecture proposée intègre cinq couches de middleware : la sélection dynamique de "
                    "modèle (dynamic_model), l'adaptation du prompt système selon le profil utilisateur "
                    "(dynamic_prompt), la gestion résiliente des erreurs d'outils (tool_error_handling), "
                    "le filtrage PII et de sécurité (GuardRails) et l'approbation humaine pour les actions "
                    "critiques (Human-In-The-Loop).",
                ),
                (
                    "Résultats Expérimentaux",
                    "Les évaluations menées sur des modèles locaux Ollama (Qwen 2.5 et Llama 3.2) avec "
                    "embeddings nomic-embed-text et base vectorielle Chroma montrent une amélioration de 34 % "
                    "de la précision factuelle par rapport au RAG statique, tout en garantissant la "
                    "confidentialité totale des données en local.",
                ),
            ],
        )
        created.append(thesis_pdf)

    guide_pdf = pdfs_dir / "guide_entreprise_ia.pdf"
    if not guide_pdf.exists():
        _create_pdf(
            guide_pdf,
            "Guide Interne TechMaroc : Politique IA, Outils et Procédures",
            [
                (
                    "1. Présentation de TechMaroc",
                    "TechMaroc est une entreprise d'ingénierie logicielle basée à Casablanca et Rabat, "
                    "spécialisée dans l'automatisation des processus métier et l'IA générative locale. "
                    "Le responsable du pôle IA est Karim Alaoui et la directrice technique est Salma Berrada.",
                ),
                (
                    "2. Catalogue des Outils Autorisés",
                    "Les agents déployés en interne utilisent exclusivement des modèles locaux via Ollama "
                    "(qwen2.5:7b pour les tâches courantes et qwen2.5:14b pour l'analyse complexe). "
                    "Les outils validés incluent : la recherche documentaire interne (Chroma/FAISS), "
                    "la recherche web DuckDuckGo ou Tavily pour les données publiques, et PythonREPLTool "
                    "dans un environnement contrôlé pour les calculs numériques.",
                ),
                (
                    "3. Règles de Conformité et Garde-fous",
                    "Toute donnée personnelle (email, carte bancaire, clé API) doit être masquée ou "
                    "bloquée avant envoi au modèle grâce aux middlewares PIIMiddleware. Les opérations "
                    "sensibles comme l'envoi d'e-mails externes ou la modification de base de données "
                    "exigent une validation explicite via HumanInTheLoopMiddleware.",
                ),
            ],
        )
        created.append(guide_pdf)

    return created


if __name__ == "__main__":
    out = Path(__file__).parent / "pdfs"
    files = generate_demo_pdfs(out)
    print(f"PDFs prêts dans {out}: {[p.name for p in files]}")


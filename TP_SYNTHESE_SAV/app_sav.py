"""Interface Web Streamlit pour le Travail de Synthèse SAV Multi-Agents."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import streamlit as st
from langchain.messages import HumanMessage

from build_sav_data import MANUALS_DIR, ensure_sav_data
from sav_orchestrator import graph

ensure_sav_data()

st.set_page_config(page_title="SAV Multi-Agents (LangGraph + MCP)", page_icon="🛠️", layout="wide")
st.title("🛠️ SAV Multi-Agents : Orchestrateur LangGraph + RAG Multimodal MCP")
st.caption(
    "Routage automatique vers `agent_documentaire` (outil MCP distant `rag_multimodal`) "
    "ou `agent_garantie` (outil local `consulter_garantie`)."
)

figures = json.loads((MANUALS_DIR / "figures_index.json").read_text(encoding="utf-8"))

with st.sidebar:
    st.header("📸 Photo jointe (optionnelle)")
    selected_img = st.selectbox(
        "Référence image appareil",
        options=["", *figures.keys()],
        format_func=lambda k: "Aucune photo" if k == "" else f"{k} — {figures[k]['title']}",
    )
    if selected_img:
        st.image(figures[selected_img]["image_path"], caption=figures[selected_img]["title"])

    st.divider()
    st.subheader("💡 Exemples du sujet")
    if st.button("Exemple 1 : Voyant clignotant PX-200", use_container_width=True):
        st.session_state.preset_q = (
            "Mon imprimante PX-200 affiche un voyant clignotant. "
            "Que signifie le pictogramme sur la photo jointe ?"
        )
        st.session_state.preset_img = "img_px200_01"
    if st.button("Exemple 2 : Garantie PX200-0042", use_container_width=True):
        st.session_state.preset_q = (
            "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042."
        )
        st.session_state.preset_img = ""

default_q = st.session_state.pop("preset_q", "")
if "preset_img" in st.session_state:
    selected_img = st.session_state.pop("preset_img")

question = st.text_area("Votre demande SAV :", value=default_q, height=100)

if st.button("🚀 Envoyer à l'orchestrateur SAV", type="primary"):
    if not question.strip():
        st.warning("Veuillez saisir une question.")
    else:
        with st.spinner("Analyse par l'orchestrateur LangGraph et traitement par l'agent spécialisé..."):
            try:
                res = asyncio.run(
                    graph.ainvoke(
                        {
                            "question": question,
                            "image_ref": selected_img,
                            "messages": [HumanMessage(content=question)],
                        }
                    )
                )
                c1, c2 = st.columns(2)
                c1.metric("Catégorie détectée", res.get("categorie", "-"))
                c2.metric("Agent sélectionné", res.get("agent_utilise", "-"))
                st.markdown("### Réponse du SAV")
                st.markdown(res.get("reponse_finale", ""))
                if selected_img and selected_img in figures:
                    st.image(
                        figures[selected_img]["image_path"],
                        caption=f"Photo analysée : {selected_img}",
                        width=380,
                    )
            except Exception as exc:  # noqa: BLE001
                st.error(
                    f"Erreur (vérifiez que `mcp_rag_multimodal_server.py` tourne sur le port 8002) : {exc}"
                )


"""Génère les données SAV : manuel PDF PX-200, figures PNG multimodales et registre de garantie."""

from __future__ import annotations

import json
from pathlib import Path
from fpdf import FPDF
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent
MANUALS_DIR = BASE_DIR / "manuals"
FIGURES_DIR = MANUALS_DIR / "figures"
DATA_DIR = BASE_DIR / "data"


def build_manual_pdf(pdf_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 10, "Manuel Technique Officiel - Imprimante Multifonction PX-200")
    pdf.ln(4)

    sections = [
        (
            "1. Panneau de controle et voyants lumineux (Voyants PX-200)",
            "L'imprimante PX-200 dispose d'un ecran LCD d'etat et de trois voyants lumineux "
            "permettant d'identifier rapidement les anomalies courantes.\n"
            "- Figure 1 (reference img_px200_01) : Voyant orange clignotant accompagne du "
            "pictogramme 'goutte d'encre avec point d'exclamation / triangle'. Ce signal "
            "indique le code erreur E-04 : cartouche d'encre cyan vide ou mal enclenchee.\n"
            "Action corrective : Ouvrir le capot avant, verifier l'enclenchement de la "
            "cartouche cyan (clic audible) ou remplacer la cartouche par une reference PX-C20, "
            "puis appuyer 3 secondes sur le bouton Reprise.",
        ),
        (
            "2. Bourrage papier et alimentation (Figure 2)",
            "- Figure 2 (reference img_px200_02) : Voyant rouge continu accompagne du "
            "pictogramme 'feuille pliee dans le bac'. Code erreur E-02 : bourrage papier dans "
            "le bac arriere ou l'unite recto-verso.\n"
            "Action corrective : Eteindre l'appareil, retirer delicatement la feuille par le "
            "capot arriere sans la dechirer, verifier qu'aucun fragment ne reste sur les rouleaux.",
        ),
        (
            "3. Connectivite reseau Wi-Fi (Figure 3)",
            "- Figure 3 (reference img_px200_03) : Voyant bleu clignotant lentement avec "
            "pictogramme 'ondes Wi-Fi'. Indique que l'imprimante PX-200 est en mode "
            "appairage WPS / configuration reseau sans fil pendant 120 secondes.",
        ),
        (
            "4. Conditions de garantie constructeur",
            "Toutes les imprimantes PX-200 beneficient d'une garantie constructeur de 24 mois "
            "a compter de la date d'achat figurant sur la facture. Pour verifier l'eligibilite, "
            "veuillez fournir le numero de serie (format PX200-XXXX) au service garantie.",
        ),
    ]

    for heading, body in sections:
        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(0, 8, heading)
        pdf.ln(1)
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, body)
        pdf.ln(4)

    pdf.output(str(pdf_path))


def build_figure_images() -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figures_spec = {
        "img_px200_01": {
            "figure_label": "Figure 1",
            "appareil": "PX-200",
            "led_color": (255, 140, 0),
            "title": "PX-200 : Voyant ORANGE clignotant",
            "pictogram": "Goutte d'encre + Triangle alerte (Code E-04)",
            "description_visuelle": (
                "Photo de l'ecran de la PX-200 montrant un voyant orange clignotant a cote "
                "d'un pictogramme de goutte d'encre et d'un triangle d'avertissement (Code E-04 : "
                "cartouche d'encre cyan vide ou mal enclenchee)."
            ),
            "manual_source": "manuel_px200.pdf - Section 1 (Figure 1, page 1)",
        },
        "img_px200_02": {
            "figure_label": "Figure 2",
            "appareil": "PX-200",
            "led_color": (220, 40, 40),
            "title": "PX-200 : Voyant ROUGE fixe",
            "pictogram": "Feuille bloquee dans bac papier (Code E-02)",
            "description_visuelle": (
                "Photo de l'ecran de la PX-200 montrant un voyant rouge fixe et un pictogramme "
                "de feuille coincée (Code E-02 : bourrage papier dans le bac arriere)."
            ),
            "manual_source": "manuel_px200.pdf - Section 2 (Figure 2, page 1)",
        },
        "img_px200_03": {
            "figure_label": "Figure 3",
            "appareil": "PX-200",
            "led_color": (40, 120, 255),
            "title": "PX-200 : Voyant BLEU clignotant",
            "pictogram": "Ondes Wi-Fi (Mode appairage WPS)",
            "description_visuelle": (
                "Photo de l'ecran de la PX-200 montrant un voyant bleu clignotant et un pictogramme "
                "Wi-Fi (mode appairage reseau WPS actif)."
            ),
            "manual_source": "manuel_px200.pdf - Section 3 (Figure 3, page 1)",
        },
    }

    index = {}
    for ref, spec in figures_spec.items():
        img_path = FIGURES_DIR / f"{ref}.png"
        img = Image.new("RGB", (520, 220), color=(30, 34, 42))
        draw = ImageDraw.Draw(img)
        # Cadre ecran LCD
        draw.rectangle([20, 20, 500, 200], outline=(110, 125, 150), width=3)
        # Voyant LED
        draw.ellipse([45, 55, 105, 115], fill=spec["led_color"], outline=(255, 255, 255), width=2)
        # Pictogramme simplifie
        draw.polygon([(170, 50), (140, 115), (200, 115)], outline=(255, 210, 60), width=3)
        draw.text((167, 72), "!", fill=(255, 210, 60))
        draw.text((225, 60), spec["title"], fill=(240, 244, 250))
        draw.text((225, 92), spec["pictogram"], fill=(200, 220, 255))
        draw.text((45, 155), f"Ref: {ref} | {spec['figure_label']}", fill=(160, 175, 195))
        img.save(img_path)

        index[ref] = {
            **spec,
            "image_path": str(img_path),
        }

    (MANUALS_DIR / "figures_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return index


def build_warranty_registry() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    registry_path = DATA_DIR / "garanties.json"
    registry = {
        "PX200-0042": {
            "numero_serie": "PX200-0042",
            "modele": "Imprimante PX-200",
            "client": "Societe Atlas Print",
            "date_achat": "2025-06-15",
            "fin_garantie": "2027-06-15",
            "duree_mois": 24,
            "statut": "SOUS_GARANTIE",
            "couverture": "Pieces, main-d'oeuvre et tete d'impression (hors consommables)",
        },
        "PX200-0010": {
            "numero_serie": "PX200-0010",
            "modele": "Imprimante PX-200",
            "client": "Cabinet Horizon",
            "date_achat": "2022-03-01",
            "fin_garantie": "2024-03-01",
            "duree_mois": 24,
            "statut": "EXPIREE",
            "couverture": "Garantie constructeur expiree",
        },
        "PX200-0099": {
            "numero_serie": "PX200-0099",
            "modele": "Imprimante PX-200 Pro",
            "client": "ENSET Labo",
            "date_achat": "2026-01-20",
            "fin_garantie": "2028-01-20",
            "duree_mois": 24,
            "statut": "SOUS_GARANTIE",
            "couverture": "Garantie etendue sur site J+1",
        },
    }
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    return registry_path


def ensure_sav_data() -> None:
    build_manual_pdf(MANUALS_DIR / "manuel_px200.pdf")
    build_figure_images()
    build_warranty_registry()


if __name__ == "__main__":
    ensure_sav_data()
    print("Donnees SAV generees dans", BASE_DIR)


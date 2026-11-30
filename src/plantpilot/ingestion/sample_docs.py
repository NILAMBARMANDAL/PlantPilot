"""Generate a small synthetic corpus of process-safety-style PDFs to ingest.

We don't have access to a real set of confidential safety data sheets /
equipment manuals, so this generates believable stand-ins: multi-section
documents with real paragraphs, a real data table (rendered as an actual PDF
table, not just text), and a real figure (a simple labelled diagram) - so the
rest of the pipeline (layout detection, OCR fallback, chunking, retrieval)
has genuine PDF structure to work with, not just plain text files.
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

styles = getSampleStyleSheet()
BODY = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10, leading=13)
H1 = styles["Heading1"]
H2 = styles["Heading2"]


def _reactor_sds() -> list:
    story = [
        Paragraph("Safety Data Sheet: Anhydrous Ammonia Storage &amp; Transfer", H1),
        Paragraph("Document ID: SDS-NH3-014  |  Revision: 7  |  Effective: 2026-01", BODY),
        Spacer(1, 12),
        Paragraph("1. Hazard Identification", H2),
        Paragraph(
            "Anhydrous ammonia is a toxic, corrosive, flammable gas under pressure. Acute exposure above "
            "300 ppm is immediately dangerous to life and health (IDLH); exposure approaching 5000 ppm is "
            "rapidly fatal. Ammonia forms flammable vapour-air mixtures between 16% "
            "and 25% by volume. All transfer operations require a documented permit-to-work and continuous "
            "gas detection.",
            BODY,
        ),
        Spacer(1, 10),
        Paragraph("2. Exposure Limits and Monitoring Thresholds", H2),
        Paragraph("Table 1 summarises the regulatory and site-specific exposure thresholds used for alarm setpoints.", BODY),
        Spacer(1, 6),
        Table(
            [
                ["Threshold", "Concentration (ppm)", "Required Action"],
                ["TWA (8-hr)", "25", "Routine monitoring, log entry"],
                ["STEL (15-min)", "35", "Supervisor notification"],
                ["Site Alarm Level 1", "50", "Evacuate non-essential personnel"],
                ["Site Alarm Level 2", "150", "Full area evacuation, don SCBA"],
                ["IDLH", "300", "Emergency shutdown, incident command activated"],
            ],
            colWidths=[1.8 * inch, 1.8 * inch, 2.6 * inch],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f2")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ]
            ),
        ),
        Spacer(1, 10),
        Paragraph("3. Relief Valve Sizing Reference", H2),
        Paragraph(
            "Pressure relief devices on ammonia storage vessels shall be sized per API 520/521 for the "
            "fire-exposure case. The relieving pressure shall not exceed 110% of the vessel design pressure. "
            "A representative relief header schematic is shown in Figure 1, indicating the storage vessel, "
            "the pilot-operated relief valve, and the routing to the emergency scrubber.",
            BODY,
        ),
    ]
    return story


def _reactor_phase_manual() -> list:
    story = [
        Paragraph("Equipment Manual: ANAMMOX Sequencing Batch Reactor (SBR-2)", H1),
        Paragraph("Document ID: EQM-SBR2-003  |  Revision: 4  |  Effective: 2026-03", BODY),
        Spacer(1, 12),
        Paragraph("1. Batch Cycle Phases", H2),
        Paragraph(
            "Each treatment cycle on SBR-2 consists of five sequential phases: fill, aeration, anoxic, "
            "settle, and draw. The aeration phase is the primary driver of ammonium oxidation; dissolved "
            "oxygen is controlled between 0.3 and 0.8 mg/L to favour ANAMMOX over nitrite-oxidising "
            "bacteria. Phase transitions are triggered automatically by the PLC based on the actuator "
            "signal sequence summarised in Table 1.",
            BODY,
        ),
        Spacer(1, 6),
        Table(
            [
                ["Phase", "Typical Duration", "Key Setpoint"],
                ["Fill", "30 min", "Inflow rate <= 15 m3/h"],
                ["Aeration", "180 min", "DO 0.3-0.8 mg/L"],
                ["Anoxic", "90 min", "DO < 0.1 mg/L"],
                ["Settle", "45 min", "No mixing or aeration"],
                ["Draw", "20 min", "Decant level <= 80% freeboard"],
            ],
            colWidths=[1.6 * inch, 1.8 * inch, 2.8 * inch],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f2")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ]
            ),
        ),
        Spacer(1, 10),
        Paragraph("2. Nitrite Accumulation and Control", H2),
        Paragraph(
            "Excess nitrite accumulation during aeration is the leading indicator of an upset batch. "
            "Per-batch nitrite is predicted from the prior batch's sensor trend using the site's "
            "Ridge/Random-Forest ensemble model; a predicted nitrite value above 12 mg/L triggers a "
            "reduced aeration setpoint for the following batch, per the control logic in Figure 1.",
            BODY,
        ),
    ]
    return story


def _ehs_incident_procedure() -> list:
    story = [
        Paragraph("Procedure: Process Safety Incident Classification and Reporting", H1),
        Paragraph("Document ID: PSM-PROC-022  |  Revision: 9  |  Effective: 2025-11", BODY),
        Spacer(1, 12),
        Paragraph("1. Incident Tiers", H2),
        Paragraph(
            "Process safety events are classified into four tiers following the API RP 754 framework. "
            "Tier 1 and Tier 2 events are loss-of-primary-containment events exceeding the threshold "
            "quantities in Table 1 for the released material's hazard category. Tier 3 events are "
            "near-misses and demands on safety systems. Tier 4 events are operating-discipline deviations.",
            BODY,
        ),
        Spacer(1, 6),
        Table(
            [
                ["Tier", "Definition", "Reporting Window"],
                ["Tier 1", "LOPC exceeding Table 2 threshold, or injury/fire/explosion", "Immediate + 24 hr report"],
                ["Tier 2", "LOPC below Tier 1 threshold but above minor threshold", "24 hr notification"],
                ["Tier 3", "Challenge to a safety system (e.g. relief valve lift)", "72 hr notification"],
                ["Tier 4", "Operating discipline / preventive-maintenance deviation", "Monthly rollup"],
            ],
            colWidths=[1.1 * inch, 3.4 * inch, 1.7 * inch],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f2")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ]
            ),
        ),
        Spacer(1, 10),
        Paragraph("2. Investigation Requirements", H2),
        Paragraph(
            "Tier 1 and Tier 2 events require a root-cause investigation using either the 5-Whys or a "
            "formal fault-tree method, documented within 30 days. The investigation workflow is "
            "illustrated in Figure 1.",
            BODY,
        ),
    ]
    return story


def _draw_simple_figure(canvas, doc):
    """A minimal labelled-box diagram, drawn directly on the page, standing
    in for an engineering schematic/flow diagram - real image content for
    the layout detector and OCR/VLM pipeline to find and describe."""
    canvas.saveState()
    x0, y0 = 1.0 * inch, 1.0 * inch
    canvas.setStrokeColor(colors.black)
    canvas.setFillColor(colors.HexColor("#f2f2f2"))
    canvas.rect(x0, y0, 1.6 * inch, 0.8 * inch, fill=1)
    canvas.rect(x0 + 2.2 * inch, y0, 1.6 * inch, 0.8 * inch, fill=1)
    canvas.line(x0 + 1.6 * inch, y0 + 0.4 * inch, x0 + 2.2 * inch, y0 + 0.4 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.drawCentredString(x0 + 0.8 * inch, y0 + 0.35 * inch, "Vessel / Reactor")
    canvas.drawCentredString(x0 + 3.0 * inch, y0 + 0.35 * inch, "Relief / Control Valve")
    canvas.setFont("Helvetica-Oblique", 8)
    canvas.drawString(x0, y0 - 0.2 * inch, "Figure 1: process schematic (generated placeholder)")
    canvas.restoreState()


_DOCS = {
    "sds_nh3_storage.pdf": _reactor_sds,
    "equipment_manual_sbr2.pdf": _reactor_phase_manual,
    "psm_incident_procedure.pdf": _ehs_incident_procedure,
}


def generate_sample_docs(out_dir: str | Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename, story_fn in _DOCS.items():
        path = out_dir / filename
        doc = SimpleDocTemplate(str(path), pagesize=LETTER, topMargin=0.8 * inch, bottomMargin=1.6 * inch)
        doc.build(story_fn(), onLaterPages=_draw_simple_figure, onFirstPage=_draw_simple_figure)
        paths.append(path)
    return paths


if __name__ == "__main__":
    from ..config import settings

    paths = generate_sample_docs(settings.sample_docs_dir)
    for p in paths:
        print("wrote", p)

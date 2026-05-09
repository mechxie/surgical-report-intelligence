"""
Surgical Report Assistant
step 4: Streamlit Dashboard

Interactive demo layer for the extraction pipeline and
evaluation framework. Four pages:

  1. Overview        — dataset summary and key metrics
  2. Report Explorer — browse individual reports
  3. Evaluation      — accuracy charts and breakdowns
  4. Quality Monitor — hallucinations and confidence flags

Author: S Xie
"""

import json
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Surgical Report Assistant",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ─────────────────────────────────────────────────────────────────────

RAW_DIR = Path("data/raw")
EXTRACTED_DIR = Path("data/extracted")
EVAL_DIR = Path("data/evaluation")
GT_PATH = EVAL_DIR / "ground_truth.json"
EVAL_RESULTS_PATH = EVAL_DIR / "evaluation_results.json"


# ── Data Loaders ──────────────────────────────────────────────────────────────

@st.cache_data
def load_ground_truth() -> dict:
    if not GT_PATH.exists():
        return {}
    with open(GT_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_evaluation_results() -> dict:
    if not EVAL_RESULTS_PATH.exists():
        return {}
    with open(EVAL_RESULTS_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_extracted(procedure_id: str) -> dict:
    path = EXTRACTED_DIR / f"{procedure_id}.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_report_text(procedure_id: str) -> str:
    path = RAW_DIR / f"{procedure_id}.txt"
    if not path.exists():
        return "Report text not found."
    return path.read_text(encoding="utf-8")


@st.cache_data
def get_all_procedure_ids() -> list:
    files = sorted(EXTRACTED_DIR.glob("*.json"))
    return [f.stem for f in files]


# ── Styling ───────────────────────────────────────────────────────────────────

def metric_colour(value: float) -> str:
    """Returns green/orange/red based on accuracy value."""
    if value >= 0.85:
        return "normal"
    elif value >= 0.70:
        return "off"
    else:
        return "inverse"


def accuracy_badge(value: float) -> str:
    """Returns a coloured HTML badge for accuracy values."""
    pct = f"{value:.1%}"
    if value >= 0.85:
        colour = "#28a745"
    elif value >= 0.70:
        colour = "#fd7e14"
    else:
        colour = "#dc3545"
    return (
        f'<span style="background-color:{colour};color:white;'
        f'padding:2px 8px;border-radius:4px;font-weight:bold;">'
        f'{pct}</span>'
    )


CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1f4e79;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #666;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #f8f9fa;
        border-left: 4px solid #1f4e79;
        padding: 12px 16px;
        border-radius: 4px;
        margin-bottom: 8px;
    }
    .field-match {
        color: #28a745;
        font-weight: bold;
    }
    .field-miss {
        color: #dc3545;
        font-weight: bold;
    }
    .field-null {
        color: #999;
        font-style: italic;
    }
    .hallucination-badge {
        background-color: #dc3545;
        color: white;
        padding: 2px 6px;
        border-radius: 3px;
        font-size: 0.75rem;
    }
    .confidence-high { color: #28a745; font-weight: bold; }
    .confidence-med  { color: #fd7e14; font-weight: bold; }
    .confidence-low  { color: #dc3545; font-weight: bold; }
    .section-divider {
        border-top: 1px solid #dee2e6;
        margin: 1rem 0;
    }
</style>
"""


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar() -> str:
    """Renders sidebar navigation and returns selected page."""
    st.sidebar.markdown("## 🦴 SRA")
    st.sidebar.markdown(
        "**Surgical Report Assistant**"
    )
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        options=[
            "📊 Overview",
            "🔍 Report Explorer",
            "📈 Evaluation Results",
            "⚠️ Quality Monitor",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Dataset**")

    gt = load_ground_truth()
    extracted_ids = get_all_procedure_ids()

    st.sidebar.markdown(f"- Reports generated: **{len(gt)}**")
    st.sidebar.markdown(f"- Reports extracted: **{len(extracted_ids)}**")

    if gt:
        procedures = list(set(v["procedure_type"] for v in gt.values()))
        for p in sorted(procedures):
            count = sum(1 for v in gt.values() if v["procedure_type"] == p)
            st.sidebar.markdown(f"  - {p}: **{count}**")

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<small>Built by S Xie<br>"
        "Health AI Portfolio Project</small>",
        unsafe_allow_html=True,
    )

    return page


# ── Page 1: Overview ──────────────────────────────────────────────────────────

def render_overview():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="main-header">🦴 Surgical Report Assistant</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sub-header">'
        'AI-powered structured data extraction from orthopaedic operative reports'
        '</div>',
        unsafe_allow_html=True,
    )

    gt = load_ground_truth()
    eval_results = load_evaluation_results()

    if not gt:
        st.warning("No data found. Run steps 1–3 first.")
        return

    # ── Top Metrics Row ──
    agg = eval_results.get("aggregated", {})

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            label="Reports Generated",
            value=len(gt),
        )
    with col2:
        st.metric(
            label="Procedures Covered",
            value=len(set(v["procedure_type"] for v in gt.values())),
        )
    with col3:
        overall_acc = agg.get("overall_accuracy", 0)
        st.metric(
            label="Overall Accuracy",
            value=f"{overall_acc:.1%}",
        )
    with col4:
        hal_rate = agg.get("hallucination_rate", 0)
        st.metric(
            label="Hallucination Rate",
            value=f"{hal_rate:.2%}",
            delta="target < 1%",
            delta_color="inverse",
        )
    with col5:
        avg_conf = agg.get("avg_confidence", 0)
        st.metric(
            label="Avg Confidence",
            value=f"{avg_conf:.3f}",
        )

    st.markdown("---")

    # ── Dataset Composition ──
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Dataset Composition")

        # Procedure type distribution
        proc_counts = {}
        for v in gt.values():
            pt = v["procedure_type"]
            proc_counts[pt] = proc_counts.get(pt, 0) + 1

        fig_proc = px.pie(
            values=list(proc_counts.values()),
            names=list(proc_counts.keys()),
            title="Reports by Procedure Type",
            color_discrete_sequence=["#1f4e79", "#2e75b6", "#9dc3e6"],
            hole=0.4,
        )
        fig_proc.update_layout(
            margin=dict(t=40, b=0, l=0, r=0),
            height=280,
        )
        st.plotly_chart(fig_proc, width='stretch')

    with col_right:
        st.subheader("Implant Manufacturer Distribution")

        mfr_counts = {}
        for v in gt.values():
            mfr = v["implant_manufacturer"]
            mfr_counts[mfr] = mfr_counts.get(mfr, 0) + 1

        colours = {
            "Stryker": "#f4a261",
            "Zimmer Biomet": "#2a9d8f",
            "Smith+Nephew": "#e76f51",
        }

        fig_mfr = px.bar(
            x=list(mfr_counts.keys()),
            y=list(mfr_counts.values()),
            title="Reports by Implant Manufacturer",
            color=list(mfr_counts.keys()),
            color_discrete_map=colours,
            labels={"x": "Manufacturer", "y": "Count"},
        )
        fig_mfr.update_layout(
            showlegend=False,
            margin=dict(t=40, b=0, l=0, r=0),
            height=280,
        )
        st.plotly_chart(fig_mfr, width='stretch')

    st.markdown("---")

    # ── Report Quality Distribution ──
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.subheader("Report Style Mix")
        style_counts = {}
        for v in gt.values():
            s = v["report_style"]
            style_counts[s] = style_counts.get(s, 0) + 1

        style_colours = {
            "detailed": "#28a745",
            "brief": "#fd7e14",
            "poor_quality": "#dc3545",
        }
        fig_style = px.pie(
            values=list(style_counts.values()),
            names=list(style_counts.keys()),
            color=list(style_counts.keys()),
            color_discrete_map=style_colours,
            hole=0.4,
        )
        fig_style.update_layout(
            margin=dict(t=10, b=0, l=0, r=0),
            height=220,
        )
        st.plotly_chart(fig_style, width='stretch')

    with col_b:
        st.subheader("Navigation / Robotics")
        nav_used = sum(1 for v in gt.values() if v["navigation_or_robotics_used"])
        nav_not = len(gt) - nav_used
        fig_nav = px.pie(
            values=[nav_used, nav_not],
            names=["Navigation Used", "Conventional"],
            color_discrete_sequence=["#1f4e79", "#dee2e6"],
            hole=0.4,
        )
        fig_nav.update_layout(
            margin=dict(t=10, b=0, l=0, r=0),
            height=220,
        )
        st.plotly_chart(fig_nav, width='stretch')

    with col_c:
        st.subheader("Documentation Quality Scores")
        quality_scores = [
            v["documentation_quality_score"] for v in gt.values()
        ]
        fig_qual = px.histogram(
            x=quality_scores,
            nbins=10,
            range_x=[1, 10],
            labels={"x": "Quality Score", "y": "Count"},
            color_discrete_sequence=["#2e75b6"],
        )
        fig_qual.update_layout(
            margin=dict(t=10, b=0, l=0, r=0),
            height=220,
        )
        st.plotly_chart(fig_qual, width='stretch')

    st.markdown("---")

    # ── Clinical Variation Summary ──
    st.subheader("Clinical Variation in Dataset")

    col1, col2, col3, col4 = st.columns(4)

    complications = sum(
        1 for v in gt.values()
        if v.get("intraoperative_complications")
    )
    bone_defects = sum(
        1 for v in gt.values()
        if v.get("bone_defect_managed")
    )
    drain_placed = sum(
        1 for v in gt.values()
        if v.get("drain_placed")
    )
    nav_used = sum(
        1 for v in gt.values()
        if v.get("navigation_or_robotics_used")
    )

    with col1:
        st.metric("With Complications", complications)
    with col2:
        st.metric("Navigation Used", nav_used)
    with col3:
        st.metric("Bone Defects", bone_defects)
    with col4:
        st.metric("Drain Placed", drain_placed)


# ── Page 2: Report Explorer ───────────────────────────────────────────────────

def render_report_explorer():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown("## 🔍 Report Explorer")
    st.markdown(
        "Browse individual operative reports and inspect "
        "extraction results against ground truth."
    )

    gt = load_ground_truth()
    procedure_ids = get_all_procedure_ids()

    if not procedure_ids:
        st.warning("No extracted reports found. Run step 2 first.")
        return

    # ── Filters ──
    col_filter1, col_filter2, col_filter3 = st.columns(3)

    with col_filter1:
        proc_types = sorted(set(
            gt[pid]["procedure_type"]
            for pid in procedure_ids
            if pid in gt
        ))
        selected_proc = st.selectbox(
            "Filter by Procedure",
            ["All"] + proc_types,
        )

    with col_filter2:
        styles = sorted(set(
            gt[pid]["report_style"]
            for pid in procedure_ids
            if pid in gt
        ))
        selected_style = st.selectbox(
            "Filter by Report Style",
            ["All"] + styles,
        )

    with col_filter3:
        manufacturers = sorted(set(
            gt[pid]["implant_manufacturer"]
            for pid in procedure_ids
            if pid in gt
        ))
        selected_mfr = st.selectbox(
            "Filter by Manufacturer",
            ["All"] + manufacturers,
        )

    # Apply filters
    filtered_ids = [
        pid for pid in procedure_ids
        if pid in gt
        and (selected_proc == "All" or gt[pid]["procedure_type"] == selected_proc)
        and (selected_style == "All" or gt[pid]["report_style"] == selected_style)
        and (selected_mfr == "All" or gt[pid]["implant_manufacturer"] == selected_mfr)
    ]

    if not filtered_ids:
        st.info("No reports match the selected filters.")
        return

    st.markdown(f"**{len(filtered_ids)} reports match filters**")

    # ── Report Selector ──
    selected_id = st.selectbox(
        "Select Report",
        filtered_ids,
        format_func=lambda pid: (
            f"{pid} — {gt[pid]['procedure_type']} "
            f"| {gt[pid]['implant_manufacturer']} {gt[pid]['implant_system']} "
            f"| {gt[pid]['report_style']}"
        ),
    )

    if not selected_id:
        return

    extracted = load_extracted(selected_id)
    report_text = load_report_text(selected_id)
    gt_record = gt[selected_id]

    st.markdown("---")

    # ── Report Header ──
    col_h1, col_h2, col_h3, col_h4 = st.columns(4)

    with col_h1:
        st.markdown(
            f'<div class="metric-card">'
            f'<strong>Procedure</strong><br>{gt_record["procedure_type"]}'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_h2:
        st.markdown(
            f'<div class="metric-card">'
            f'<strong>Implant</strong><br>'
            f'{gt_record["implant_manufacturer"]} — {gt_record["implant_system"]}'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_h3:
        overall_conf = extracted.get(
            "extraction_metadata", {}
        ).get("overall_confidence", 0)
        conf_class = (
            "confidence-high" if overall_conf >= 0.85
            else "confidence-med" if overall_conf >= 0.70
            else "confidence-low"
        )
        st.markdown(
            f'<div class="metric-card">'
            f'<strong>Extraction Confidence</strong><br>'
            f'<span class="{conf_class}">{overall_conf:.3f}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_h4:
        style = gt_record["report_style"]
        style_colours = {
            "detailed": "#28a745",
            "brief": "#fd7e14",
            "poor_quality": "#dc3545",
        }
        colour = style_colours.get(style, "#666")
        st.markdown(
            f'<div class="metric-card">'
            f'<strong>Report Style</strong><br>'
            f'<span style="color:{colour};font-weight:bold;">{style}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Main Content: Report Text + Extraction ──
    tab1, tab2, tab3 = st.tabs([
        "📄 Report Text",
        "🔬 Extraction vs Ground Truth",
        "📋 Raw JSON",
    ])

    with tab1:
        st.markdown("#### Operative Report")
        st.text_area(
            label="Operative Report Text",
            value=report_text,
            height=500,
            label_visibility="collapsed",
        )

    with tab2:
        _render_extraction_comparison(extracted, gt_record)

    with tab3:
        col_json1, col_json2 = st.columns(2)
        with col_json1:
            st.markdown("**Extracted JSON**")
            st.json(extracted)
        with col_json2:
            st.markdown("**Ground Truth**")
            st.json(gt_record)


def _render_extraction_comparison(extracted: dict, gt: dict):
    """
    Renders a structured side-by-side comparison of
    extracted values vs ground truth for all key fields.
    """
    st.markdown("#### Extraction vs Ground Truth")
    st.markdown(
        "✅ Match    ❌ Mismatch    "
        "⬜ Both null    🔶 Hallucination    "
        "🔷 Missed",
        unsafe_allow_html=True,
    )

    def render_field_row(
        label: str,
        ext_val,
        gt_val,
        compare: str = "exact",
    ):
        """
        Renders a single field comparison row.
        Uses robust matching to handle common LLM formatting variations:
        - Extra words around the core value
        - Substring matches (e.g. NAVIO vs Smith+Nephew NAVIO)
        - Whitespace and hidden character differences
        - Size format variations (Size 3 vs size 3)
        """

        def normalise(val) -> str:
            """Strip, lowercase, remove extra whitespace and special chars."""
            import re
            return re.sub(r'\s+', ' ', str(val).strip().lower())

        def is_substring_match(ext, gt) -> bool:
            """
            Check if either value contains the other as a substring.
            Handles cases like:
            extracted = 'NAVIO'
            gt        = 'Smith+Nephew NAVIO'
            or
            extracted = '9mm polyethylene insert'
            gt        = '9mm'
            """
            ext_n = normalise(ext)
            gt_n = normalise(gt)
            return ext_n in gt_n or gt_n in ext_n

        def is_token_overlap_match(ext, gt, threshold=0.5) -> bool:
            """
            Token overlap match for cases where extracted has
            extra descriptive words around the core value.
            e.g. '9mm polyethylene insert' vs '9mm'
            """
            import re
            ext_tokens = set(re.findall(r'\b\w+\b', normalise(ext)))
            gt_tokens = set(re.findall(r'\b\w+\b', normalise(gt)))
            if not gt_tokens:
                return False
            overlap = len(ext_tokens & gt_tokens) / len(gt_tokens)
            return overlap >= threshold

        # Determine match based on compare type
        if ext_val is None and gt_val is None:
            icon = "⬜"
        elif ext_val is not None and gt_val is None:
            icon = "🔶"  # hallucination
        elif ext_val is None and gt_val is not None:
            icon = "🔷"  # missed
        else:
            # Run comparison
            if compare == "boolean":
                def to_bool(v):
                    if isinstance(v, bool):
                        return v
                    if v is None:
                        return None
                    return str(v).strip().lower() in ("true", "yes", "1")
                is_match = to_bool(ext_val) == to_bool(gt_val)

            elif compare == "numeric":
                try:
                    is_match = (
                        abs(float(ext_val) - float(gt_val))
                        / max(float(gt_val), 1) <= 0.10
                    ) if ext_val and gt_val else ext_val == gt_val
                except (TypeError, ValueError):
                    is_match = False

            elif compare == "semantic":
                # For semantic fields use substring or token overlap
                is_match = (
                    normalise(ext_val) == normalise(gt_val)
                    or is_substring_match(ext_val, gt_val)
                    or is_token_overlap_match(ext_val, gt_val)
                )

            else:
                # Default exact — but with substring fallback
                # This handles:
                #   "Size 3" vs "Size 3"          → exact after normalise
                #   "NAVIO" vs "Smith+Nephew NAVIO" → substring match
                #   "9mm polyethylene insert" vs "9mm" → substring match
                is_match = (
                    normalise(ext_val) == normalise(gt_val)
                    or is_substring_match(ext_val, gt_val)
                )

            icon = "✅" if is_match else "❌"

        col1, col2, col3, col4 = st.columns([3, 4, 4, 1])
        with col1:
            st.markdown(f"**{label}**")
        with col2:
            display = str(ext_val) if ext_val is not None else "*null*"
            st.markdown(display)
        with col3:
            display = str(gt_val) if gt_val is not None else "*null*"
            st.markdown(display)
        with col4:
            st.markdown(icon)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Procedure section
    st.markdown("##### 🏥 Procedure")
    render_field_row(
        "Type",
        extracted.get("procedure", {}).get("type"),
        gt.get("procedure_type"),
    )
    render_field_row(
        "Approach",
        extracted.get("procedure", {}).get("approach"),
        gt.get("approach"),
    )
    render_field_row(
        "Anaesthesia",
        extracted.get("procedure", {}).get("anaesthesia"),
        gt.get("anaesthesia_type"),
    )
    conf = extracted.get("procedure", {}).get("confidence", 0)
    st.caption(f"Section confidence: {conf:.2f}")

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Diagnoses section
    st.markdown("##### 🩺 Diagnoses")
    render_field_row(
        "Preoperative",
        extracted.get("diagnoses", {}).get("preoperative"),
        gt.get("primary_diagnosis_preop"),
        compare="semantic",
    )
    render_field_row(
        "Postoperative",
        extracted.get("diagnoses", {}).get("postoperative"),
        gt.get("primary_diagnosis_postop"),
        compare="semantic",
    )
    conf = extracted.get("diagnoses", {}).get("confidence", 0)
    st.caption(f"Section confidence: {conf:.2f}")

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Implants section
    st.markdown("##### 🔩 Implants")
    render_field_row(
        "Manufacturer",
        extracted.get("implants", {}).get("manufacturer"),
        gt.get("implant_manufacturer"),
    )
    render_field_row(
        "System",
        extracted.get("implants", {}).get("system"),
        gt.get("implant_system"),
    )
    render_field_row(
        "Fixation",
        extracted.get("implants", {}).get("fixation_method"),
        gt.get("fixation_method"),
    )
    render_field_row(
        "Femoral Size",
        extracted.get("implants", {}).get("femoral_component_size"),
        gt.get("femoral_component_size"),
    )
    render_field_row(
        "Tibial Size",
        extracted.get("implants", {}).get("tibial_component_size"),
        gt.get("tibial_component_size"),
    )
    render_field_row(
        "Insert Size",
        extracted.get("implants", {}).get("insert_size"),
        gt.get("insert_size"),
    )
    render_field_row(
        "Patella Resurfaced",
        extracted.get("implants", {}).get("patella_resurfaced"),
        gt.get("patella_resurfaced"),
        compare="boolean",
    )
    render_field_row(
        "Cup Size (THR)",
        extracted.get("implants", {}).get("acetabular_cup_size"),
        gt.get("acetabular_cup_size"),
    )
    render_field_row(
        "Stem Size (THR)",
        extracted.get("implants", {}).get("femoral_stem_size"),
        gt.get("femoral_stem_size"),
    )
    render_field_row(
        "Head Size (THR)",
        extracted.get("implants", {}).get("femoral_head_size"),
        gt.get("femoral_head_size"),
    )
    conf = extracted.get("implants", {}).get("confidence", 0)
    st.caption(f"Section confidence: {conf:.2f}")

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Technique section
    st.markdown("##### ⚙️ Technique")
    render_field_row(
        "Navigation Used",
        extracted.get("technique", {}).get("navigation_or_robotics_used"),
        gt.get("navigation_or_robotics_used"),
        compare="boolean",
    )
    render_field_row(
        "Navigation System",
        extracted.get("technique", {}).get("navigation_system"),
        gt.get("navigation_system"),
    )
    render_field_row(
        "Alignment Technique",
        extracted.get("technique", {}).get("alignment_technique"),
        gt.get("alignment_technique"),
    )
    render_field_row(
        "Soft Tissue Balancing",
        extracted.get("technique", {}).get("soft_tissue_balancing_documented"),
        gt.get("soft_tissue_balancing_documented"),
        compare="boolean",
    )
    render_field_row(
        "Bone Defect Managed",
        extracted.get("technique", {}).get("bone_defect_managed"),
        gt.get("bone_defect_managed"),
        compare="boolean",
    )
    conf = extracted.get("technique", {}).get("confidence", 0)
    st.caption(f"Section confidence: {conf:.2f}")

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Outcomes section
    st.markdown("##### 📊 Outcomes")
    render_field_row(
        "Blood Loss (ml)",
        extracted.get("outcomes", {}).get("estimated_blood_loss_ml"),
        gt.get("estimated_blood_loss_ml"),
        compare="numeric",
    )
    render_field_row(
        "Duration (min)",
        extracted.get("outcomes", {}).get("operative_duration_minutes"),
        gt.get("operative_duration_minutes"),
        compare="numeric",
    )
    render_field_row(
        "Tourniquet Used",
        extracted.get("outcomes", {}).get("tourniquet_used"),
        gt.get("tourniquet_used"),
        compare="boolean",
    )
    render_field_row(
        "Tourniquet Time (min)",
        extracted.get("outcomes", {}).get("tourniquet_time_minutes"),
        gt.get("tourniquet_time_minutes"),
        compare="numeric",
    )
    render_field_row(
        "Drain Placed",
        extracted.get("outcomes", {}).get("drain_placed"),
        gt.get("drain_placed"),
        compare="boolean",
    )
    conf = extracted.get("outcomes", {}).get("confidence", 0)
    st.caption(f"Section confidence: {conf:.2f}")

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Documentation quality
    st.markdown("##### 📝 Documentation Quality")
    render_field_row(
        "Quality Score (1-10)",
        extracted.get("documentation_quality", {}).get("score"),
        gt.get("documentation_quality_score"),
        compare="numeric",
    )

    flags = extracted.get("documentation_quality", {}).get("flags", [])
    if flags:
        st.markdown("**Flags raised:**")
        for flag in flags:
            st.markdown(f"  - ⚠️ `{flag}`")


# ── Page 3: Evaluation Results ────────────────────────────────────────────────

def render_evaluation_results():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown("## 📈 Evaluation Results")
    st.markdown(
        "Field-level accuracy, section performance, "
        "procedure breakdown, and confidence calibration."
    )

    eval_results = load_evaluation_results()
    if not eval_results:
        st.warning("No evaluation results found. Run step 3 first.")
        return

    agg = eval_results["aggregated"]

    # ── Top Metrics ──
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "Overall Accuracy",
            f"{agg['overall_accuracy']:.1%}",
        )
    with col2:
        st.metric(
            "Avg Confidence",
            f"{agg['avg_confidence']:.3f}",
        )
    with col3:
        st.metric(
            "Hallucination Rate",
            f"{agg['hallucination_rate']:.2%}",
        )
    with col4:
        st.metric(
            "False Negatives",
            agg["total_false_negatives"],
        )

    st.markdown("---")

    # ── Section Accuracy Chart ──
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Accuracy by Section")
        section_acc = agg["section_accuracy"]

        section_order = [
            "procedure", "diagnoses", "findings",
            "implants", "technique", "outcomes",
            "documentation_quality",
        ]
        sections = [s for s in section_order if s in section_acc]
        values = [section_acc[s] for s in sections]
        colours = [
            "#28a745" if v >= 0.85
            else "#fd7e14" if v >= 0.70
            else "#dc3545"
            for v in values
        ]

        fig_section = go.Figure(go.Bar(
            x=[f"{v:.1%}" for v in values],
            y=sections,
            orientation="h",
            marker_color=colours,
            text=[f"{v:.1%}" for v in values],
            textposition="outside",
        ))
        fig_section.add_vline(
            x=0.85,
            line_dash="dash",
            line_color="gray",
            annotation_text="85% target",
        )
        fig_section.update_layout(
            height=350,
            margin=dict(t=20, b=20, l=20, r=60),
            xaxis=dict(range=[0, 1.1], tickformat=".0%"),
            showlegend=False,
        )
        st.plotly_chart(fig_section, width='stretch')

    with col_right:
        st.subheader("Accuracy by Report Style")
        style_acc = agg["style_accuracy"]

        style_colours_map = {
            "detailed": "#28a745",
            "brief": "#fd7e14",
            "poor_quality": "#dc3545",
        }

        fig_style = go.Figure(go.Bar(
            x=list(style_acc.keys()),
            y=list(style_acc.values()),
            marker_color=[
                style_colours_map.get(s, "#2e75b6")
                for s in style_acc.keys()
            ],
            text=[f"{v:.1%}" for v in style_acc.values()],
            textposition="outside",
        ))
        fig_style.add_hline(
            y=0.85,
            line_dash="dash",
            line_color="gray",
            annotation_text="85% target",
        )
        fig_style.update_layout(
            height=350,
            margin=dict(t=20, b=20, l=20, r=20),
            yaxis=dict(range=[0, 1.1], tickformat=".0%"),
            showlegend=False,
        )
        st.plotly_chart(fig_style, width='stretch')

    st.markdown("---")

    # ── Procedure Type Accuracy ──
    st.subheader("Accuracy by Procedure Type")
    proc_acc = agg["procedure_accuracy"]

    proc_colours = {
        "Total Knee Replacement": "#1f4e79",
        "Total Hip Replacement": "#2e75b6",
        "Unicompartmental Knee Replacement": "#9dc3e6",
    }

    fig_proc = go.Figure(go.Bar(
        x=list(proc_acc.keys()),
        y=list(proc_acc.values()),
        marker_color=[
            proc_colours.get(p, "#2e75b6")
            for p in proc_acc.keys()
        ],
        text=[f"{v:.1%}" for v in proc_acc.values()],
        textposition="outside",
    ))
    fig_proc.add_hline(
        y=0.85,
        line_dash="dash",
        line_color="gray",
        annotation_text="85% target",
    )
    fig_proc.update_layout(
        height=320,
        margin=dict(t=20, b=20, l=20, r=20),
        yaxis=dict(range=[0, 1.1], tickformat=".0%"),
        showlegend=False,
    )
    st.plotly_chart(fig_proc, width='stretch')

    st.markdown("---")

    # ── Confidence Calibration ──
    st.subheader("Confidence Calibration")
    st.markdown(
        "A well-calibrated model has actual accuracy ≈ stated confidence. "
        "The dashed line shows perfect calibration."
    )

    calibration = agg.get("calibration", {})
    bucket_labels = list(calibration.keys())
    actual_acc = [
        calibration[b]["accuracy"] or 0
        for b in bucket_labels
    ]
    # Midpoints for ideal calibration line
    ideal = [0.95, 0.85, 0.75, 0.60, 0.25]

    fig_cal = go.Figure()
    fig_cal.add_trace(go.Bar(
        name="Actual Accuracy",
        x=bucket_labels,
        y=actual_acc,
        marker_color="#2e75b6",
        text=[f"{v:.1%}" for v in actual_acc],
        textposition="outside",
    ))
    fig_cal.add_trace(go.Scatter(
        name="Ideal Calibration",
        x=bucket_labels,
        y=ideal,
        mode="lines+markers",
        line=dict(dash="dash", color="gray"),
        marker=dict(size=8),
    ))
    fig_cal.update_layout(
        height=350,
        margin=dict(t=20, b=20, l=20, r=20),
        yaxis=dict(range=[0, 1.1], tickformat=".0%"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_cal, width='stretch')

    st.markdown("---")

    # ── Per-Report Accuracy Table ──
    st.subheader("Per-Report Accuracy")

    per_report = eval_results.get("per_report", [])
    if per_report:
        df = pd.DataFrame([
            {
                "ID": r["procedure_id"],
                "Procedure": r["procedure_type"],
                "Style": r["report_style"],
                "Accuracy": r["accuracy"],
                "Confidence": r["overall_confidence"],
                "Hallucinations": r["hallucination_count"],
                "False Negatives": r["false_negative_count"],
            }
            for r in per_report
        ])

        # Colour accuracy column
        def colour_accuracy(val):
            if val >= 0.85:
                return "background-color: #d4edda"
            elif val >= 0.70:
                return "background-color: #fff3cd"
            else:
                return "background-color: #f8d7da"

        styled_df = df.style.map(
            colour_accuracy,
            subset=["Accuracy"]
        ).format({
            "Accuracy": "{:.1%}",
            "Confidence": "{:.3f}",
        })

        st.dataframe(styled_df, width='stretch', height=400)


# ── Page 4: Quality Monitor ───────────────────────────────────────────────────

def render_quality_monitor():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown("## ⚠️ Quality Monitor")
    st.markdown(
        "Hallucination detection, low-confidence flags, "
        "and documentation quality analysis."
    )

    eval_results = load_evaluation_results()
    gt = load_ground_truth()

    if not eval_results:
        st.warning("No evaluation results found. Run step 3 first.")
        return

    agg = eval_results["aggregated"]
    per_report = eval_results.get("per_report", [])

    # ── Hallucination Summary ──
    st.subheader("🔴 Hallucination Analysis")

    hal_fields = agg.get("hallucination_fields", {})
    total_hal = agg.get("total_hallucinations", 0)
    hal_rate = agg.get("hallucination_rate", 0)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "Total Hallucinations",
            total_hal,
            delta="target: 0",
            delta_color="inverse",
        )
    with col2:
        st.metric(
            "Hallucination Rate",
            f"{hal_rate:.2%}",
        )
    with col3:
        reports_with_hal = sum(
            1 for r in per_report if r["hallucination_count"] > 0
        )
        st.metric(
            "Reports with Hallucinations",
            reports_with_hal,
        )

    if hal_fields:
        st.markdown("**Hallucinations by Field**")

        high_stakes = {
            "implants.manufacturer", "implants.system",
            "implants.fixation_method",
            "technique.navigation_or_robotics_used",
            "technique.alignment_technique",
            "technique.bone_defect_managed",
            "outcomes.intraoperative_complications",
        }

        hal_df = pd.DataFrame([
            {
                "Field": field,
                "Count": count,
                "Risk Level": "HIGH" if field in high_stakes else "MEDIUM",
            }
            for field, count in sorted(
                hal_fields.items(),
                key=lambda x: x[1],
                reverse=True,
            )
        ])

        def colour_risk(val):
            if val == "HIGH":
                return "background-color: #f8d7da; color: #721c24"
            return "background-color: #fff3cd; color: #856404"

        st.dataframe(
            hal_df.style.map(colour_risk, subset=["Risk Level"]),
            width='stretch',
        )
    else:
        st.success("✅ Zero hallucinations detected across all reports.")

    st.markdown("---")

    # ── Low Confidence Flags ──
    st.subheader("🟡 Low Confidence Reports")
    st.markdown(
        "Reports with overall confidence below 0.70 "
        "should be flagged for human review."
    )

    low_conf_reports = [
        r for r in per_report
        if r["overall_confidence"] < 0.70
    ]

    if low_conf_reports:
        st.warning(
            f"{len(low_conf_reports)} reports below confidence threshold (0.70)"
        )
        low_conf_df = pd.DataFrame([
            {
                "ID": r["procedure_id"],
                "Procedure": r["procedure_type"],
                "Style": r["report_style"],
                "Confidence": r["overall_confidence"],
                "Accuracy": r["accuracy"],
                "Action": "🔍 Human Review Required",
            }
            for r in low_conf_reports
        ])
        st.dataframe(
            low_conf_df.style.format({
                "Confidence": "{:.3f}",
                "Accuracy": "{:.1%}",
            }),
            width='stretch',
        )
    else:
        st.success("✅ All reports above confidence threshold (0.70).")

    st.markdown("---")

    # ── Documentation Quality Distribution ──
    st.subheader("📝 Documentation Quality Analysis")

    col_qa, col_qb = st.columns(2)

    with col_qa:
        # GT quality score distribution
        quality_scores = [
            v["documentation_quality_score"] for v in gt.values()
        ]
        fig_q = px.histogram(
            x=quality_scores,
            nbins=10,
            range_x=[1, 10],
            title="Ground Truth Quality Score Distribution",
            labels={"x": "Quality Score (1-10)", "y": "Count"},
            color_discrete_sequence=["#1f4e79"],
        )
        fig_q.update_layout(height=300, margin=dict(t=40, b=20))
        st.plotly_chart(fig_q, width='stretch')

    with col_qb:
        # Extracted vs GT quality score scatter
        extracted_scores = []
        gt_scores = []
        ids = []

        for r in per_report:
            pid = r["procedure_id"]
            if pid in gt:
                gt_score = gt[pid]["documentation_quality_score"]
                ext_data = load_extracted(pid)
                ext_score = ext_data.get(
                    "documentation_quality", {}
                ).get("score")

                if ext_score is not None:
                    extracted_scores.append(ext_score)
                    gt_scores.append(gt_score)
                    ids.append(pid)

        if extracted_scores:
            fig_scatter = px.scatter(
                x=gt_scores,
                y=extracted_scores,
                hover_name=ids,
                title="Extracted vs Ground Truth Quality Score",
                labels={
                    "x": "Ground Truth Score",
                    "y": "Extracted Score",
                },
                color_discrete_sequence=["#2e75b6"],
            )
            # Perfect agreement line
            fig_scatter.add_trace(go.Scatter(
                x=[1, 10],
                y=[1, 10],
                mode="lines",
                line=dict(dash="dash", color="gray"),
                name="Perfect Agreement",
            ))
            fig_scatter.update_layout(
                height=300,
                margin=dict(t=40, b=20),
            )
            st.plotly_chart(fig_scatter, width='stretch')

    st.markdown("---")

    # ── Missing Fields Analysis ──
    st.subheader("📋 Missing Fields Analysis")
    st.markdown(
        "Fields intentionally omitted in poor quality reports — "
        "verifies the LLM correctly returns null rather than hallucinating."
    )

    missing_field_counts = {}
    for v in gt.values():
        for field in v.get("missing_fields", []):
            missing_field_counts[field] = (
                missing_field_counts.get(field, 0) + 1
            )

    if missing_field_counts:
        fig_missing = px.bar(
            x=list(missing_field_counts.keys()),
            y=list(missing_field_counts.values()),
            title="Intentionally Omitted Fields in Dataset",
            labels={"x": "Field", "y": "Count"},
            color_discrete_sequence=["#6c757d"],
        )
        fig_missing.update_layout(
            height=280,
            margin=dict(t=40, b=20),
        )
        st.plotly_chart(fig_missing, width='stretch')


# ── Main App ──────────────────────────────────────────────────────────────────

def main():
    page = render_sidebar()

    if page == "📊 Overview":
        render_overview()
    elif page == "🔍 Report Explorer":
        render_report_explorer()
    elif page == "📈 Evaluation Results":
        render_evaluation_results()
    elif page == "⚠️ Quality Monitor":
        render_quality_monitor()


if __name__ == "__main__":
    main()
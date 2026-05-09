"""
Surgical Report Assistant
step 1: Synthetic Operative Report Generator
Domain: Orthopaedic Surgery (TKR / THR / UKR)
Implant Systems: Stryker, Zimmer Biomet, Smith+Nephew
Version: Ollama (local, free, Windows-compatible)

Generates 30 realistic synthetic orthopaedic operative reports
with controlled clinical variation, implant-level detail, and
structured ground truth for evaluation in step 3.

Author: S Xie
"""

import json
import random
import yaml
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
import ollama
from rich.console import Console
from rich.progress import track

console = Console()


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Ground Truth Schema ───────────────────────────────────────────────────────

@dataclass
class GroundTruth:
    """
    Structured ground truth for each orthopaedic operative report.

    This defines every field we expect the LLM extractor to recover
    in step 2. Having this before generation is what makes
    our evaluation framework rigorous in step 3.

    Fields are grouped by:
    - Report metadata
    - Standard surgical fields (shared across procedures)
    - Orthopaedic-specific fields (implant, alignment, technique)
    - Documentation quality
    """

    # ── Metadata ──────────────────────────────────────────────────
    procedure_id: str
    procedure_type: str
    surgeon_grade: str          # consultant / registrar / fellow
    report_style: str           # detailed / brief / poor_quality

    # ── Standard Surgical Fields ──────────────────────────────────
    approach: str               # e.g. medial parapatellar / posterior / medial
    anaesthesia_type: str       # general / spinal / combined
    primary_diagnosis_preop: str
    primary_diagnosis_postop: str
    key_findings: list
    intraoperative_complications: list
    estimated_blood_loss_ml: Optional[int]
    operative_duration_minutes: Optional[int]
    drain_placed: bool
    tourniquet_used: bool
    tourniquet_time_minutes: Optional[int]

    # ── Implant Fields ────────────────────────────────────────────
    implant_manufacturer: str           # Stryker / Zimmer Biomet / Smith+Nephew
    implant_system: str                 # e.g. Triathlon / Persona / Journey II
    fixation_method: str                # cemented / cementless / hybrid
    femoral_component_size: Optional[str]
    tibial_component_size: Optional[str]
    insert_size: Optional[str]          # TKR/UKR only
    acetabular_cup_size: Optional[str]  # THR only
    femoral_stem_size: Optional[str]    # THR only
    femoral_head_size: Optional[str]    # THR only
    bearing_surface: Optional[str]      # THR: ceramic/metal/poly head + liner

    # ── Technique Fields ──────────────────────────────────────────
    navigation_or_robotics_used: bool
    navigation_system: Optional[str]    # e.g. Stryker Mako, Zimmer Rosa
    alignment_technique: Optional[str]  # mechanical / kinematic / anatomic
    patella_resurfaced: Optional[bool]  # TKR/UKR only
    bone_defect_managed: bool
    bone_defect_method: Optional[str]   # augment / cement / graft
    soft_tissue_balancing_documented: bool

    # ── Documentation Quality ─────────────────────────────────────
    documentation_quality_score: int    # 1-10
    missing_fields: list


# ── Implant Systems ───────────────────────────────────────────────────────────
# Clinically accurate implant systems from each manufacturer.
# These reflect real product lines you would encounter in UK practice.

IMPLANT_SYSTEMS = {

    "total_knee_replacement": {
        "Stryker": [
            {
                "system": "Triathlon",
                "fixation": ["cemented", "cementless", "hybrid"],
                "bearing": ["cruciate retaining", "posterior stabilised"],
                "navigation": "Stryker Mako",
            },
            {
                "system": "Triathlon TS",
                "fixation": ["cemented"],
                "bearing": ["posterior stabilised"],
                "navigation": "Stryker Mako",
            },
        ],
        "Zimmer Biomet": [
            {
                "system": "Persona",
                "fixation": ["cemented", "cementless"],
                "bearing": ["cruciate retaining", "posterior stabilised"],
                "navigation": "Zimmer Rosa",
            },
            {
                "system": "NexGen",
                "fixation": ["cemented"],
                "bearing": ["cruciate retaining", "posterior stabilised"],
                "navigation": None,
            },
        ],
        "Smith+Nephew": [
            {
                "system": "Journey II",
                "fixation": ["cemented", "cementless"],
                "bearing": ["cruciate retaining", "bicruciate retaining"],
                "navigation": "Smith+Nephew NAVIO",
            },
            {
                "system": "LEGION",
                "fixation": ["cemented", "cementless"],
                "bearing": ["cruciate retaining", "posterior stabilised"],
                "navigation": "Smith+Nephew NAVIO",
            },
        ],
    },

    "total_hip_replacement": {
        "Stryker": [
            {
                "system": "Accolade II / Trident",
                "stem": "Accolade II",
                "cup": "Trident",
                "fixation": ["cementless", "hybrid"],
                "bearing_heads": ["ceramic", "metal"],
                "bearing_liners": ["highly cross-linked polyethylene", "ceramic"],
                "navigation": "Stryker Mako",
            },
            {
                "system": "Exeter / Trident",
                "stem": "Exeter",
                "cup": "Trident",
                "fixation": ["cemented", "hybrid"],
                "bearing_heads": ["ceramic", "metal"],
                "bearing_liners": ["highly cross-linked polyethylene"],
                "navigation": None,
            },
        ],
        "Zimmer Biomet": [
            {
                "system": "Taperloc / Continuum",
                "stem": "Taperloc",
                "cup": "Continuum",
                "fixation": ["cementless"],
                "bearing_heads": ["ceramic", "metal"],
                "bearing_liners": ["highly cross-linked polyethylene", "ceramic"],
                "navigation": "Zimmer Rosa",
            },
            {
                "system": "CPT / Trilogy",
                "stem": "CPT",
                "cup": "Trilogy",
                "fixation": ["cemented", "hybrid"],
                "bearing_heads": ["ceramic", "metal"],
                "bearing_liners": ["highly cross-linked polyethylene"],
                "navigation": None,
            },
        ],
        "Smith+Nephew": [
            {
                "system": "Anthology / R3",
                "stem": "Anthology",
                "cup": "R3",
                "fixation": ["cementless", "hybrid"],
                "bearing_heads": ["ceramic", "metal"],
                "bearing_liners": ["highly cross-linked polyethylene", "ceramic"],
                "navigation": None,
            },
            {
                "system": "Exeter V40 / R3",
                "stem": "Exeter V40",
                "cup": "R3",
                "fixation": ["cemented", "hybrid"],
                "bearing_heads": ["ceramic"],
                "bearing_liners": ["highly cross-linked polyethylene"],
                "navigation": None,
            },
        ],
    },

    "unicompartmental_knee_replacement": {
        "Stryker": [
            {
                "system": "Triathlon PKR",
                "fixation": ["cemented"],
                "navigation": "Stryker Mako",
            },
        ],
        "Zimmer Biomet": [
            {
                "system": "Oxford Partial Knee",
                "fixation": ["cemented"],
                "navigation": None,
            },
            {
                "system": "Vanguard M",
                "fixation": ["cemented"],
                "navigation": "Zimmer Rosa",
            },
        ],
        "Smith+Nephew": [
            {
                "system": "Journey UNI",
                "fixation": ["cemented"],
                "navigation": "Smith+Nephew NAVIO",
            },
            {
                "system": "LEGION UNI",
                "fixation": ["cemented"],
                "navigation": "Smith+Nephew NAVIO",
            },
        ],
    },
}


# ── Procedure Clinical Configurations ─────────────────────────────────────────

PROCEDURE_CONFIGS = {

    "total_knee_replacement": {
        "full_name": "Total Knee Replacement",
        "short_name": "TKR",
        "prefix": "TKR",
        "approaches": [
            "medial parapatellar",
            "subvastus",
            "midvastus",
        ],
        "anaesthesia_options": [
            "Spinal anaesthesia",
            "General anaesthesia",
            "Combined spinal-epidural anaesthesia",
        ],
        "preop_diagnoses": [
            "Severe primary osteoarthritis of the right knee",
            "Severe primary osteoarthritis of the left knee",
            "End-stage osteoarthritis of the right knee with varus deformity",
            "End-stage osteoarthritis of the left knee with valgus deformity",
            "Severe osteoarthritis of the right knee with fixed flexion deformity",
            "Post-traumatic osteoarthritis of the left knee",
            "Rheumatoid arthritis of the right knee — end stage",
        ],
        "postop_diagnoses": [
            "Severe primary osteoarthritis of the right knee",
            "Severe primary osteoarthritis of the left knee",
            "Tricompartmental osteoarthritis with varus deformity",
            "Tricompartmental osteoarthritis with valgus deformity",
            "Tricompartmental osteoarthritis with bone loss",
        ],
        "findings_pool": [
            "Severe tricompartmental cartilage loss with exposed subchondral bone",
            "Significant varus deformity with medial compartment collapse",
            "Significant valgus deformity with lateral compartment collapse",
            "Fixed flexion deformity of approximately 15 degrees",
            "Medial osteophyte formation",
            "Lateral osteophyte formation",
            "Anterior osteophyte formation causing impingement",
            "Medial tibial bone defect requiring management",
            "Synovitis noted throughout the joint",
            "Anterior cruciate ligament absent or attenuated",
            "Posterior cruciate ligament intact",
            "Medial collateral ligament intact and competent",
            "Patellofemoral compartment with full thickness cartilage loss",
            "Moderate patellofemoral arthritis",
        ],
        "complications_pool": [
            "Minor bleeding from geniculate vessel controlled with diathermy",
            "Small medial collateral ligament fibre tear — managed conservatively",
            "Patella eversion difficult — lateral release performed",
            "Minor bone defect on medial tibial plateau — managed with cement",
        ],
        "alignment_techniques": [
            "mechanical alignment",
            "kinematic alignment",
            "anatomic alignment",
            "restricted kinematic alignment",
        ],
        "has_patella": True,
        "has_insert": True,
        "has_cup": False,
        "has_stem": False,
    },

    "total_hip_replacement": {
        "full_name": "Total Hip Replacement",
        "short_name": "THR",
        "prefix": "THR",
        "approaches": [
            "posterior approach",
            "direct anterior approach",
            "anterolateral approach",
            "direct lateral approach (Hardinge)",
        ],
        "anaesthesia_options": [
            "Spinal anaesthesia",
            "General anaesthesia",
            "Combined spinal-epidural anaesthesia",
        ],
        "preop_diagnoses": [
            "Severe primary osteoarthritis of the right hip",
            "Severe primary osteoarthritis of the left hip",
            "End-stage osteoarthritis of the right hip",
            "End-stage osteoarthritis of the left hip",
            "Avascular necrosis of the right femoral head",
            "Avascular necrosis of the left femoral head",
            "Dysplastic osteoarthritis of the right hip",
            "Rheumatoid arthritis of the left hip — end stage",
            "Post-traumatic osteoarthritis of the right hip",
        ],
        "postop_diagnoses": [
            "Severe primary osteoarthritis of the right hip",
            "Severe primary osteoarthritis of the left hip",
            "Osteoarthritis with significant femoral head collapse",
            "Avascular necrosis with femoral head collapse",
            "Dysplastic osteoarthritis with acetabular deficiency",
        ],
        "findings_pool": [
            "Severely worn femoral head with loss of sphericity",
            "Complete cartilage loss in the acetabulum",
            "Significant osteophyte formation at acetabular rim",
            "Femoral head collapse consistent with avascular necrosis",
            "Acetabular protrusio noted",
            "Dysplastic acetabulum with deficient superior wall",
            "Femoral head osteophytes requiring removal prior to dislocation",
            "Thickened and inflamed joint capsule",
            "Ligamentum teres absent",
            "Moderate leg length discrepancy pre-operatively",
            "Good bone stock in acetabulum",
            "Posterior capsule and short external rotators preserved for repair",
        ],
        "complications_pool": [
            "Minor bleeding from capsular vessels controlled with diathermy",
            "Calcar crack noted during stem insertion — managed with cerclage wire",
            "Acetabular component required additional screw fixation",
            "Intraoperative leg length check performed — satisfactory",
        ],
        "alignment_techniques": None,
        "has_patella": False,
        "has_insert": False,
        "has_cup": True,
        "has_stem": True,
    },

    "unicompartmental_knee_replacement": {
        "full_name": "Unicompartmental Knee Replacement",
        "short_name": "UKR",
        "prefix": "UKR",
        "approaches": [
            "minimally invasive medial approach",
            "minimally invasive lateral approach",
            "standard medial parapatellar approach",
        ],
        "anaesthesia_options": [
            "Spinal anaesthesia",
            "General anaesthesia",
            "Combined spinal-epidural anaesthesia",
        ],
        "preop_diagnoses": [
            "Isolated medial compartment osteoarthritis of the right knee",
            "Isolated medial compartment osteoarthritis of the left knee",
            "Isolated lateral compartment osteoarthritis of the right knee",
            "Medial compartment osteoarthritis with intact ACL",
            "Anteromedial osteoarthritis of the right knee",
        ],
        "postop_diagnoses": [
            "Isolated medial compartment osteoarthritis",
            "Isolated lateral compartment osteoarthritis",
            "Anteromedial osteoarthritis with preserved ACL",
            "Medial compartment osteoarthritis with full thickness cartilage loss",
        ],
        "findings_pool": [
            "Full thickness cartilage loss in medial compartment",
            "Full thickness cartilage loss in lateral compartment",
            "Intact anterior cruciate ligament confirmed intraoperatively",
            "Preserved lateral compartment cartilage",
            "Preserved medial compartment cartilage",
            "Intact posterior cruciate ligament",
            "Correctable varus deformity confirmed under anaesthesia",
            "Minimal patellofemoral arthritis — suitable for UKR",
            "Medial tibial bone defect — small and manageable",
            "Osteophytes removed from medial femoral condyle",
            "Flexion gap and extension gap balanced satisfactorily",
        ],
        "complications_pool": [
            "Minor bleeding controlled with diathermy",
            "Small tibial plateau crack — managed with screw fixation",
            "Medial collateral ligament tension checked and satisfactory",
        ],
        "alignment_techniques": [
            "mechanical alignment",
            "kinematic alignment",
        ],
        "has_patella": False,
        "has_insert": True,
        "has_cup": False,
        "has_stem": False,
    },
}

# Fields that may be intentionally omitted in lower quality reports
OPTIONAL_FIELDS = [
    "estimated_blood_loss",
    "operative_duration",
    "tourniquet_time",
    "alignment_technique",
    "soft_tissue_balancing",
    "component_sizes",
]

# Report style definitions
REPORT_STYLES = {
    "detailed": {
        "description": (
            "thorough and well-structured with all standard fields present, "
            "full implant documentation including sizes and fixation method, "
            "alignment technique documented, rich intraoperative narrative"
        ),
        "quality_range": (8, 10),
        "missing_count": 0,
    },
    "brief": {
        "description": (
            "concise but clinically adequate, implant system and fixation "
            "documented but sizes may be absent, most fields present"
        ),
        "quality_range": (6, 8),
        "missing_count": 1,
    },
    "poor_quality": {
        "description": (
            "poorly documented with missing implant details, no alignment "
            "technique documented, vague intraoperative narrative, "
            "missing standard fields — reflects a rushed report"
        ),
        "quality_range": (3, 5),
        "missing_count": 3,
    },
}


# ── Component Size Generators ─────────────────────────────────────────────────

def random_tkr_sizes() -> dict:
    """Generates realistic TKR component sizes."""
    return {
        "femoral": random.choice(["Size 3", "Size 4", "Size 5", "Size 6", "Size 7"]),
        "tibial": random.choice(["Size 3", "Size 4", "Size 5", "Size 6"]),
        "insert": random.choice(["9mm", "10mm", "11mm", "12mm", "13mm"]),
        "patella": random.choice(["29mm", "32mm", "35mm", "38mm"]),
    }

def random_thr_sizes() -> dict:
    """Generates realistic THR component sizes."""
    return {
        "cup": random.choice(["48mm", "50mm", "52mm", "54mm", "56mm", "58mm"]),
        "stem": random.choice(["Size 1", "Size 2", "Size 3", "Size 4",
                               "Size 5", "Size 6"]),
        "head": random.choice(["28mm", "32mm", "36mm", "40mm"]),
    }

def random_ukr_sizes() -> dict:
    """Generates realistic UKR component sizes."""
    return {
        "femoral": random.choice(["Size B", "Size C", "Size D",
                                  "Size E", "Size F"]),
        "tibial": random.choice(["Size 1", "Size 2", "Size 3", "Size 4"]),
        "insert": random.choice(["3mm", "4mm", "5mm", "6mm", "7mm"]),
    }


# ── Ground Truth Generator ────────────────────────────────────────────────────

def generate_ground_truth(
    procedure_key: str,
    procedure_id: str,
    style_key: str,
) -> GroundTruth:
    """
    Programmatically generates structured ground truth BEFORE
    generating the report text.

    Every field is determined here first, then the LLM is instructed
    to write a report consistent with these values.
    This is what makes our M3 evaluation framework possible.
    """
    proc = PROCEDURE_CONFIGS[procedure_key]
    style = REPORT_STYLES[style_key]

    # Missing fields
    missing_count = style["missing_count"]
    missing_fields = (
        random.sample(OPTIONAL_FIELDS, k=missing_count)
        if missing_count > 0 else []
    )

    # Clinical content
    key_findings = random.sample(
        proc["findings_pool"],
        k=random.randint(3, 5)
    )
    has_complication = (
        random.random() < 0.25
        and len(proc["complications_pool"]) > 0
    )
    complications = (
        [random.choice(proc["complications_pool"])]
        if has_complication else []
    )

    # Implant selection
    manufacturer = random.choice(["Stryker", "Zimmer Biomet", "Smith+Nephew"])
    implant_options = IMPLANT_SYSTEMS[procedure_key][manufacturer]
    implant = random.choice(implant_options)
    fixation = random.choice(implant["fixation"])

    # Navigation — 40% chance if system available
    nav_system = implant.get("navigation")
    use_navigation = (nav_system is not None) and (random.random() < 0.4)

    # Alignment technique
    alignment = None
    if proc["alignment_techniques"] and "alignment_technique" not in missing_fields:
        alignment = random.choice(proc["alignment_techniques"])

    # Bearing surface (THR only)
    bearing = None
    if procedure_key == "total_hip_replacement":
        head = random.choice(implant["bearing_heads"])
        liner = random.choice(implant["bearing_liners"])
        bearing = f"{head} head on {liner} liner"

    # Component sizes
    include_sizes = "component_sizes" not in missing_fields
    sizes = {}
    if include_sizes:
        if procedure_key == "total_knee_replacement":
            sizes = random_tkr_sizes()
        elif procedure_key == "total_hip_replacement":
            sizes = random_thr_sizes()
        elif procedure_key == "unicompartmental_knee_replacement":
            sizes = random_ukr_sizes()

    # Tourniquet
    tourniquet = procedure_key != "total_hip_replacement"
    tourniquet_time = (
        random.randint(45, 90)
        if tourniquet and "tourniquet_time" not in missing_fields
        else None
    )

    # Measurements
    ebl = (
        None if "estimated_blood_loss" in missing_fields
        else random.choice([50, 75, 100, 150, 200, 250, 300])
    )
    duration = (
        None if "operative_duration" in missing_fields
        else random.randint(60, 130)
    )

    # Patella resurfacing (TKR only — 50% resurfaced)
    patella_resurfaced = None
    if proc["has_patella"]:
        patella_resurfaced = random.random() < 0.5

    # Bone defect (15% chance)
    bone_defect = random.random() < 0.15
    bone_defect_method = (
        random.choice(["cement augmentation", "metal augment", "bone graft"])
        if bone_defect else None
    )

    # Quality score
    q_min, q_max = style["quality_range"]
    quality_score = random.randint(q_min, q_max)

    return GroundTruth(
        # Metadata
        procedure_id=procedure_id,
        procedure_type=proc["full_name"],
        surgeon_grade=random.choice(["consultant", "registrar", "fellow"]),
        report_style=style_key,

        # Standard surgical
        approach=random.choice(proc["approaches"]),
        anaesthesia_type=random.choice(proc["anaesthesia_options"]),
        primary_diagnosis_preop=random.choice(proc["preop_diagnoses"]),
        primary_diagnosis_postop=random.choice(proc["postop_diagnoses"]),
        key_findings=key_findings,
        intraoperative_complications=complications,
        estimated_blood_loss_ml=ebl,
        operative_duration_minutes=duration,
        drain_placed=random.random() < 0.3,
        tourniquet_used=tourniquet,
        tourniquet_time_minutes=tourniquet_time,

        # Implant
        implant_manufacturer=manufacturer,
        implant_system=implant["system"],
        fixation_method=fixation,
        femoral_component_size=sizes.get("femoral"),
        tibial_component_size=sizes.get("tibial"),
        insert_size=sizes.get("insert"),
        acetabular_cup_size=sizes.get("cup"),
        femoral_stem_size=sizes.get("stem"),
        femoral_head_size=sizes.get("head"),
        bearing_surface=bearing,

        # Technique
        navigation_or_robotics_used=use_navigation,
        navigation_system=nav_system if use_navigation else None,
        alignment_technique=alignment,
        patella_resurfaced=patella_resurfaced,
        bone_defect_managed=bone_defect,
        bone_defect_method=bone_defect_method,
        soft_tissue_balancing_documented=(
            False if "soft_tissue_balancing" in missing_fields
            else random.random() < 0.7
        ),

        # Quality
        documentation_quality_score=quality_score,
        missing_fields=missing_fields,
    )


# ── Prompt Builder ────────────────────────────────────────────────────────────

def build_generation_prompt(
    procedure_key: str,
    gt: GroundTruth,
) -> str:
    """
    Builds a detailed generation prompt from ground truth values.
    The LLM writes a natural clinical report consistent with
    the ground truth — not a template fill-in.
    """
    proc = PROCEDURE_CONFIGS[procedure_key]
    style = REPORT_STYLES[gt.report_style]

    # Format findings and complications
    findings_text = "\n".join(f"  - {f}" for f in gt.key_findings)
    complications_text = (
        "\n".join(f"  - {c}" for c in gt.intraoperative_complications)
        if gt.intraoperative_complications
        else "  - None"
    )

    # Format missing fields instruction
    missing_text = (
        "\n".join(f"  - {f}" for f in gt.missing_fields)
        if gt.missing_fields
        else "  - None (include all standard fields)"
    )

    # Implant detail block
    implant_block = _build_implant_block(procedure_key, gt)

    # Technique block
    technique_block = _build_technique_block(procedure_key, gt)

    # Measurements
    ebl_text = (
        f"{gt.estimated_blood_loss_ml}ml"
        if gt.estimated_blood_loss_ml is not None
        else "OMIT THIS FIELD"
    )
    duration_text = (
        f"{gt.operative_duration_minutes} minutes"
        if gt.operative_duration_minutes is not None
        else "OMIT THIS FIELD"
    )
    tourniquet_text = (
        f"Tourniquet applied. Tourniquet time: {gt.tourniquet_time_minutes} minutes."
        if gt.tourniquet_used and gt.tourniquet_time_minutes
        else "Tourniquet applied." if gt.tourniquet_used
        else "No tourniquet used."
    )

    return f"""You are an experienced orthopaedic surgeon writing an operative report \
for a UK NHS hospital.

Write a realistic, clinically accurate operative report for the procedure below.
Use natural medical language exactly as a real orthopaedic surgeon would write.
Write in proper clinical prose — not bullet points.
Do not add disclaimers, commentary, or any text outside the report itself.

===PROCEDURE===
Procedure: {proc['full_name']}
Patient ID: {gt.procedure_id}
Surgeon grade: {gt.surgeon_grade}
Report style: {style['description']}

===CLINICAL DETAILS===
Approach: {gt.approach}
Anaesthesia: {gt.anaesthesia_type}
Preoperative diagnosis: {gt.primary_diagnosis_preop}
Postoperative diagnosis: {gt.primary_diagnosis_postop}
Estimated blood loss: {ebl_text}
Operative duration: {duration_text}
{tourniquet_text}
Drain placed: {gt.drain_placed}

===INTRAOPERATIVE FINDINGS===
Weave these naturally into the Findings section:
{findings_text}

===IMPLANT DETAILS===
{implant_block}

===TECHNIQUE===
{technique_block}

===COMPLICATIONS===
{complications_text}

===FIELDS TO DELIBERATELY OMIT===
Do not mention these anywhere in the report:
{missing_text}

===REQUIRED REPORT FORMAT===
Use these sections in order:

OPERATIVE REPORT
Patient ID / Date of Surgery / Procedure / Surgeon / Assistant

PREOPERATIVE DIAGNOSIS
POSTOPERATIVE DIAGNOSIS
ANAESTHESIA
FINDINGS
PROCEDURE
IMPLANTS USED
COMPLICATIONS
ESTIMATED BLOOD LOSS
TOURNIQUET
DRAINS
CLOSURE

Begin the report now:"""


def _build_implant_block(procedure_key: str, gt: GroundTruth) -> str:
    """Builds the implant instruction block for the prompt."""
    lines = [
        f"Manufacturer: {gt.implant_manufacturer}",
        f"System: {gt.implant_system}",
        f"Fixation: {gt.fixation_method}",
    ]

    if procedure_key == "total_knee_replacement":
        if gt.femoral_component_size:
            lines.append(f"Femoral component: {gt.femoral_component_size}")
        if gt.tibial_component_size:
            lines.append(f"Tibial component: {gt.tibial_component_size}")
        if gt.insert_size:
            lines.append(f"Tibial insert: {gt.insert_size} polyethylene insert")
        if gt.patella_resurfaced is not None:
            lines.append(
                f"Patella: {'resurfaced' if gt.patella_resurfaced else 'not resurfaced'}"
            )
        if gt.bearing_surface is None:
            bearing = random.choice(["cruciate retaining", "posterior stabilised"])
            lines.append(f"Bearing: {bearing}")

    elif procedure_key == "total_hip_replacement":
        if gt.acetabular_cup_size:
            lines.append(f"Acetabular cup: {gt.acetabular_cup_size}")
        if gt.femoral_stem_size:
            lines.append(f"Femoral stem: {gt.femoral_stem_size}")
        if gt.femoral_head_size:
            lines.append(f"Femoral head: {gt.femoral_head_size}")
        if gt.bearing_surface:
            lines.append(f"Bearing surface: {gt.bearing_surface}")

    elif procedure_key == "unicompartmental_knee_replacement":
        if gt.femoral_component_size:
            lines.append(f"Femoral component: {gt.femoral_component_size}")
        if gt.tibial_component_size:
            lines.append(f"Tibial component: {gt.tibial_component_size}")
        if gt.insert_size:
            lines.append(f"Insert: {gt.insert_size} polyethylene insert")

    return "\n".join(lines)


def _build_technique_block(procedure_key: str, gt: GroundTruth) -> str:
    """Builds the technique instruction block for the prompt."""
    lines = []

    if gt.navigation_or_robotics_used and gt.navigation_system:
        lines.append(
            f"Navigation/robotics: {gt.navigation_system} used for component positioning"
        )
    else:
        lines.append("Navigation/robotics: conventional instrumentation used")

    if gt.alignment_technique:
        lines.append(f"Alignment technique: {gt.alignment_technique}")

    if gt.soft_tissue_balancing_documented:
        lines.append("Soft tissue balancing: document that balancing was assessed and satisfactory")
    else:
        lines.append("Soft tissue balancing: do NOT mention soft tissue balancing")

    if gt.bone_defect_managed and gt.bone_defect_method:
        lines.append(f"Bone defect: present and managed with {gt.bone_defect_method}")
    else:
        lines.append("Bone defect: none identified")

    return "\n".join(lines)


# ── Single Report Generator ───────────────────────────────────────────────────

def generate_single_report(
    procedure_key: str,
    procedure_id: str,
    style_key: str,
    model: str = "llama3.1",
) -> tuple:
    """
    Generates one synthetic orthopaedic operative report using Ollama.
    Returns (report_text, ground_truth).
    """
    gt = generate_ground_truth(procedure_key, procedure_id, style_key)
    prompt = build_generation_prompt(procedure_key, gt)

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an experienced orthopaedic surgeon with 15 years "
                    "of practice in a UK NHS teaching hospital. You write clear, "
                    "accurate operative reports using proper orthopaedic terminology. "
                    "Never add disclaimers or meta-commentary outside the report."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        options={
            "temperature": 0.7,
            "num_predict": 1200,
        },
    )

    report_text = response["message"]["content"]
    return report_text, gt


# ── Main Pipeline ─────────────────────────────────────────────────────────────

def generate_all_reports(config: dict) -> None:
    """
    Generates the full synthetic orthopaedic dataset:
    - 30 reports across TKR, THR, UKR (10 each)
    - Style mix: 4 detailed, 4 brief, 2 poor quality per procedure
    - Saves each report as .txt
    - Saves all ground truth as ground_truth.json
    """
    output_dir = Path(config["paths"]["raw_reports"])
    eval_dir = Path(config["paths"]["evaluation"])
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    model = config["models"]["local"]
    procedures = config["generation"]["procedures"]
    reports_per_procedure = config["generation"]["reports_per_procedure"]

    # Style distribution per procedure
    style_pool = (
        ["detailed"] * 4 +
        ["brief"] * 4 +
        ["poor_quality"] * 2
    )

    all_ground_truths = {}
    total_generated = 0

    console.print("\n[bold green]" + "=" * 58)
    console.print(" Surgical Report Assistant")
    console.print(" step 1 — Orthopaedic Synthetic Data Generation")
    console.print("[bold green]""=" * 58 + "[/bold green]")
    console.print(f"\n  [cyan]Model:[/cyan]    {model}")
    console.print(f"  [cyan]Reports:[/cyan]  {len(procedures) * reports_per_procedure} total")
    console.print(f"  [cyan]Domain:[/cyan]   TKR / THR / UKR\n")

    for procedure_key in procedures:
        proc_name = PROCEDURE_CONFIGS[procedure_key]["full_name"]
        prefix = PROCEDURE_CONFIGS[procedure_key]["prefix"]

        console.print(f"\n[bold yellow]▶ {proc_name}[/bold yellow]")

        styles = style_pool.copy()
        random.shuffle(styles)

        for i in track(
            range(reports_per_procedure),
            description=f"  Generating {proc_name}...",
        ):
            procedure_id = f"{prefix}-{i+1:03d}"
            style_key = styles[i]

            try:
                report_text, gt = generate_single_report(
                    procedure_key=procedure_key,
                    procedure_id=procedure_id,
                    style_key=style_key,
                    model=model,
                )

                # Save report
                report_file = output_dir / f"{procedure_id}.txt"
                report_file.write_text(report_text, encoding="utf-8")

                # Store ground truth
                all_ground_truths[procedure_id] = asdict(gt)
                total_generated += 1

            except Exception as e:
                console.print(f"\n  [red]✗ Error on {procedure_id}: {e}[/red]")
                continue

    # Save ground truth
    gt_file = eval_dir / "ground_truth.json"
    with open(gt_file, "w", encoding="utf-8") as f:
        json.dump(all_ground_truths, f, indent=2)

    _print_summary(all_ground_truths, total_generated, gt_file)


def _print_summary(
    ground_truths: dict,
    total: int,
    gt_file: Path,
) -> None:
    """Prints a clean dataset summary."""
    styles = [v["report_style"] for v in ground_truths.values()]
    complications = sum(
        1 for v in ground_truths.values()
        if v["intraoperative_complications"]
    )
    nav_used = sum(
        1 for v in ground_truths.values()
        if v["navigation_or_robotics_used"]
    )
    bone_defects = sum(
        1 for v in ground_truths.values()
        if v["bone_defect_managed"]
    )

    # Manufacturer breakdown
    manufacturers = [v["implant_manufacturer"] for v in ground_truths.values()]
    stryker = manufacturers.count("Stryker")
    zimmer = manufacturers.count("Zimmer Biomet")
    sn = manufacturers.count("Smith+Nephew")

    avg_quality = (
        sum(v["documentation_quality_score"] for v in ground_truths.values())
        / len(ground_truths)
    )

    console.print(f"\n[bold green]{'=' * 58}[/bold green]")
    console.print("[bold green] Generation Complete[/bold green]")
    console.print(f"[bold green]{'=' * 58}[/bold green]\n")
    console.print(f"  [bold]Total reports:[/bold]         {total}")
    console.print(f"  [bold]Detailed style:[/bold]        {styles.count('detailed')}")
    console.print(f"  [bold]Brief style:[/bold]           {styles.count('brief')}")
    console.print(f"  [bold]Poor quality:[/bold]          {styles.count('poor_quality')}")
    console.print(f"\n  [bold]Stryker implants:[/bold]      {stryker}")
    console.print(f"  [bold]Zimmer Biomet:[/bold]         {zimmer}")
    console.print(f"  [bold]Smith+Nephew:[/bold]          {sn}")
    console.print(f"\n  [bold]With complications:[/bold]    {complications}")
    console.print(f"  [bold]Navigation used:[/bold]       {nav_used}")
    console.print(f"  [bold]Bone defects:[/bold]          {bone_defects}")
    console.print(f"  [bold]Avg quality score:[/bold]     {avg_quality:.1f}/10")
    console.print(f"\n  [bold]Reports →[/bold]  data/raw/")
    console.print(f"  [bold]Ground truth →[/bold]  {gt_file}\n")


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = load_config()
    generate_all_reports(config)
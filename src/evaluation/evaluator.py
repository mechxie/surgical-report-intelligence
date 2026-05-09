"""
Surgical Report Assistant
step 3: Evaluation Framework

Systematically evaluates LLM extraction quality against ground truth.

Evaluation dimensions:
  - Field-level accuracy (exact match, numeric tolerance, semantic)
  - Section-level performance summary
  - Confidence calibration analysis
  - Hallucination detection
  - Failure mode analysis
  - Report style breakdown (detailed vs brief vs poor_quality)

Outputs:
  - data/evaluation/evaluation_results.json  (full results)
  - data/evaluation/evaluation_report.txt    (human-readable report)

Author: S Xie
"""

import json
import yaml
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from datetime import datetime
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Field Evaluation Schema ───────────────────────────────────────────────────

@dataclass
class FieldResult:
    """
    Evaluation result for a single extracted field
    in a single report.
    """
    procedure_id: str
    section: str
    field_name: str
    extracted_value: object
    ground_truth_value: object
    match_type: str         # exact / numeric_tolerance / semantic / null_correct
                            # / false_positive / false_negative / hallucination
    is_correct: bool
    confidence: Optional[float]
    notes: str


@dataclass
class ReportEvaluation:
    """
    Aggregated evaluation result for a single report.
    """
    procedure_id: str
    procedure_type: str
    report_style: str
    model_used: str
    overall_confidence: float
    total_fields: int
    correct_fields: int
    accuracy: float
    hallucination_count: int
    false_negative_count: int
    field_results: list
    section_accuracies: dict


# ── Field Comparison Logic ────────────────────────────────────────────────────

def compare_exact(extracted, ground_truth) -> tuple:
    """
    Robust exact match with substring fallback.
    Handles common LLM formatting variations:
    - Extra descriptive words around core value
    - Partial name matches (NAVIO vs Smith+Nephew NAVIO)
    - Hidden whitespace differences
    """
    import re

    if extracted is None and ground_truth is None:
        return True, "null_correct"
    if extracted is None and ground_truth is not None:
        return False, "false_negative"
    if extracted is not None and ground_truth is None:
        return False, "hallucination"

    def normalise(val) -> str:
        return re.sub(r'\s+', ' ', str(val).strip().lower())

    ext_n = normalise(extracted)
    gt_n = normalise(ground_truth)

    # Strategy 1 — exact after normalisation
    if ext_n == gt_n:
        return True, "exact"

    # Strategy 2 — substring match
    # handles 'NAVIO' vs 'Smith+Nephew NAVIO'
    # handles '9mm polyethylene insert' vs '9mm'
    if ext_n in gt_n or gt_n in ext_n:
        return True, "exact"

    return False, "exact"

def compare_numeric(
    extracted,
    ground_truth,
    tolerance_pct: float = 0.10,
) -> tuple:
    """
    Numeric comparison with percentage tolerance.
    Default 10% tolerance for measurements like blood loss, duration.

    Clinical rationale: a surgeon documenting 100ml vs 110ml is
    not a meaningful clinical difference. Exact match is too strict.
    """
    if extracted is None and ground_truth is None:
        return True, "null_correct"

    if extracted is None and ground_truth is not None:
        return False, "false_negative"

    if extracted is not None and ground_truth is None:
        return False, "hallucination"

    try:
        ext_val = float(extracted)
        gt_val = float(ground_truth)

        if gt_val == 0:
            match = ext_val == 0
        else:
            pct_diff = abs(ext_val - gt_val) / abs(gt_val)
            match = pct_diff <= tolerance_pct

        return match, "numeric_tolerance"

    except (ValueError, TypeError):
        return False, "type_error"


def compare_boolean(extracted, ground_truth) -> tuple:
    """
    Boolean field comparison.
    Handles string representations: 'true'/'false', 'yes'/'no'.
    """
    if extracted is None and ground_truth is None:
        return True, "null_correct"

    if extracted is None and ground_truth is not None:
        return False, "false_negative"

    if extracted is not None and ground_truth is None:
        return False, "hallucination"

    # Normalise to bool
    def to_bool(val):
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in ("true", "yes", "1")
        return bool(val)

    match = to_bool(extracted) == to_bool(ground_truth)
    return match, "exact"


def compare_semantic(extracted, ground_truth) -> tuple:
    """
    Semantic similarity for free-text fields.
    Uses token overlap (Jaccard similarity) as a lightweight
    proxy for semantic match — no external dependencies needed.

    Threshold: 0.4 Jaccard similarity = correct match.
    This is intentionally lenient for clinical text where
    paraphrasing is expected and acceptable.
    """
    if extracted is None and ground_truth is None:
        return True, "null_correct"

    if extracted is None and ground_truth is not None:
        return False, "false_negative"

    if extracted is not None and ground_truth is None:
        return False, "hallucination"

    # Tokenise and compute Jaccard similarity
    def tokenise(text: str) -> set:
        # Remove punctuation, lowercase, split
        import re
        tokens = re.findall(r'\b\w+\b', str(text).lower())
        # Remove common stop words for better signal
        stop_words = {
            'the', 'a', 'an', 'of', 'and', 'or', 'with',
            'was', 'were', 'is', 'are', 'to', 'in', 'on',
            'at', 'for', 'by', 'from', 'as', 'no', 'not'
        }
        return set(t for t in tokens if t not in stop_words)

    ext_tokens = tokenise(str(extracted))
    gt_tokens = tokenise(str(ground_truth))

    if not ext_tokens and not gt_tokens:
        return True, "semantic"

    union = ext_tokens | gt_tokens
    intersection = ext_tokens & gt_tokens

    jaccard = len(intersection) / len(union) if union else 0.0
    match = jaccard >= 0.4

    return match, "semantic"


def compare_list(extracted, ground_truth) -> tuple:
    """
    List field comparison — e.g. complications, findings, missing_fields.
    Checks for meaningful overlap rather than exact list match.

    Logic:
    - Both empty → correct
    - One empty, one not → false negative or hallucination
    - Both non-empty → check if extracted captures ground truth items
    """
    # Normalise to lists
    ext_list = extracted if isinstance(extracted, list) else []
    gt_list = ground_truth if isinstance(ground_truth, list) else []

    if not ext_list and not gt_list:
        return True, "null_correct"

    if not ext_list and gt_list:
        return False, "false_negative"

    if ext_list and not gt_list:
        return False, "hallucination"

    # Both non-empty — check token overlap across all items
    ext_text = " ".join(str(x) for x in ext_list).lower()
    gt_text = " ".join(str(x) for x in gt_list).lower()

    import re
    ext_tokens = set(re.findall(r'\b\w+\b', ext_text))
    gt_tokens = set(re.findall(r'\b\w+\b', gt_text))

    stop_words = {'the', 'a', 'an', 'of', 'and', 'or', 'with', 'was', 'no'}
    ext_tokens -= stop_words
    gt_tokens -= stop_words

    if not gt_tokens:
        return True, "null_correct"

    recall = len(ext_tokens & gt_tokens) / len(gt_tokens)
    match = recall >= 0.5

    return match, "semantic"


# ── Field Mapping ─────────────────────────────────────────────────────────────

# Maps each extracted field to:
# - its location in the extracted JSON
# - its location in the ground truth
# - the comparison method to use
# - whether it is a high-stakes field (used for hallucination weighting)

FIELD_MAP = [
    # Section, extracted_path, gt_key, compare_fn, high_stakes
    ("procedure",   "procedure.type",               "procedure_type",                       "exact",    True),
    ("procedure",   "procedure.approach",            "approach",                             "exact",    False),
    ("procedure",   "procedure.anaesthesia",         "anaesthesia_type",                     "exact",    False),
    ("diagnoses",   "diagnoses.preoperative",        "primary_diagnosis_preop",              "semantic", False),
    ("diagnoses",   "diagnoses.postoperative",       "primary_diagnosis_postop",             "semantic", False),
    ("implants",    "implants.manufacturer",         "implant_manufacturer",                 "exact",    True),
    ("implants",    "implants.system",               "implant_system",                       "exact",    True),
    ("implants",    "implants.fixation_method",      "fixation_method",                      "exact",    True),
    ("implants",    "implants.femoral_component_size","femoral_component_size",              "exact",    False),
    ("implants",    "implants.tibial_component_size","tibial_component_size",                "exact",    False),
    ("implants",    "implants.insert_size",          "insert_size",                          "exact",    False),
    ("implants",    "implants.patella_resurfaced",   "patella_resurfaced",                   "boolean",  False),
    ("implants",    "implants.acetabular_cup_size",  "acetabular_cup_size",                  "exact",    False),
    ("implants",    "implants.femoral_stem_size",    "femoral_stem_size",                    "exact",    False),
    ("implants",    "implants.femoral_head_size",    "femoral_head_size",                    "exact",    False),
    ("technique",   "technique.navigation_or_robotics_used", "navigation_or_robotics_used", "boolean",  True),
    ("technique",   "technique.navigation_system",  "navigation_system",                    "exact",    False),
    ("technique",   "technique.alignment_technique","alignment_technique",                  "exact",    True),
    ("technique",   "technique.soft_tissue_balancing_documented","soft_tissue_balancing_documented","boolean",False),
    ("technique",   "technique.bone_defect_managed","bone_defect_managed",                  "boolean",  True),
    ("outcomes",    "outcomes.estimated_blood_loss_ml","estimated_blood_loss_ml",            "numeric",  False),
    ("outcomes",    "outcomes.operative_duration_minutes","operative_duration_minutes",      "numeric",  False),
    ("outcomes",    "outcomes.tourniquet_used",      "tourniquet_used",                      "boolean",  False),
    ("outcomes",    "outcomes.tourniquet_time_minutes","tourniquet_time_minutes",            "numeric",  False),
    ("outcomes",    "outcomes.drain_placed",         "drain_placed",                         "boolean",  False),
    ("outcomes",    "outcomes.intraoperative_complications","intraoperative_complications",  "list",     True),
    ("documentation_quality","documentation_quality.score","documentation_quality_score",   "numeric",  False),
]


def get_nested_value(data: dict, path: str):
    """
    Retrieves a value from a nested dict using dot notation.
    e.g. get_nested_value(data, 'implants.manufacturer')
    Returns None if path does not exist.
    """
    keys = path.split(".")
    current = data
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return None
    return current


# ── Single Report Evaluator ───────────────────────────────────────────────────

def evaluate_single_report(
    procedure_id: str,
    extracted: dict,
    ground_truth: dict,
) -> ReportEvaluation:
    """
    Evaluates all extractable fields for a single report.
    Compares extracted values against ground truth using
    the appropriate comparison method for each field type.
    """
    field_results = []
    section_scores = {}

    # Get section-level confidence from extraction
    def get_section_confidence(section: str) -> Optional[float]:
        return extracted.get(section, {}).get("confidence")

    for (section, ext_path, gt_key,
         compare_method, high_stakes) in FIELD_MAP:

        extracted_val = get_nested_value(extracted, ext_path)
        gt_val = ground_truth.get(gt_key)

        # Select comparison function
        if compare_method == "exact":
            is_correct, match_type = compare_exact(extracted_val, gt_val)
        elif compare_method == "numeric":
            is_correct, match_type = compare_numeric(extracted_val, gt_val)
        elif compare_method == "boolean":
            is_correct, match_type = compare_boolean(extracted_val, gt_val)
        elif compare_method == "semantic":
            is_correct, match_type = compare_semantic(extracted_val, gt_val)
        elif compare_method == "list":
            is_correct, match_type = compare_list(extracted_val, gt_val)
        else:
            is_correct, match_type = False, "unknown"

        # Build notes for interesting cases
        notes = ""
        if match_type == "hallucination":
            notes = f"HALLUCINATION: extracted '{extracted_val}' but GT is null"
        elif match_type == "false_negative":
            notes = f"MISSED: GT='{gt_val}' but extracted null"
        elif not is_correct and match_type not in ("hallucination", "false_negative"):
            notes = f"WRONG: extracted='{extracted_val}' GT='{gt_val}'"

        field_result = FieldResult(
            procedure_id=procedure_id,
            section=section,
            field_name=ext_path.split(".")[-1],
            extracted_value=extracted_val,
            ground_truth_value=gt_val,
            match_type=match_type,
            is_correct=is_correct,
            confidence=get_section_confidence(section),
            notes=notes,
        )
        field_results.append(field_result)

        # Accumulate section scores
        if section not in section_scores:
            section_scores[section] = {"correct": 0, "total": 0}
        section_scores[section]["total"] += 1
        if is_correct:
            section_scores[section]["correct"] += 1

    # Compute metrics
    total_fields = len(field_results)
    correct_fields = sum(1 for r in field_results if r.is_correct)
    accuracy = correct_fields / total_fields if total_fields > 0 else 0.0

    hallucination_count = sum(
        1 for r in field_results if r.match_type == "hallucination"
    )
    false_negative_count = sum(
        1 for r in field_results if r.match_type == "false_negative"
    )

    # Section-level accuracies
    section_accuracies = {
        section: (
            scores["correct"] / scores["total"]
            if scores["total"] > 0 else 0.0
        )
        for section, scores in section_scores.items()
    }

    return ReportEvaluation(
        procedure_id=procedure_id,
        procedure_type=ground_truth.get("procedure_type", "Unknown"),
        report_style=ground_truth.get("report_style", "Unknown"),
        model_used=extracted.get(
            "extraction_metadata", {}
        ).get("model_used", "unknown"),
        overall_confidence=extracted.get(
            "extraction_metadata", {}
        ).get("overall_confidence", 0.0),
        total_fields=total_fields,
        correct_fields=correct_fields,
        accuracy=accuracy,
        hallucination_count=hallucination_count,
        false_negative_count=false_negative_count,
        field_results=field_results,
        section_accuracies=section_accuracies,
    )


# ── Batch Evaluator ───────────────────────────────────────────────────────────

def run_evaluation(config: dict) -> dict:
    """
    Runs the full evaluation pipeline:
    1. Loads all extracted JSONs and ground truth
    2. Evaluates each report
    3. Aggregates results
    4. Saves full results JSON
    5. Prints rich evaluation report
    """
    extracted_dir = Path(config["paths"]["extracted"])
    eval_dir = Path(config["paths"]["evaluation"])
    gt_path = eval_dir / "ground_truth.json"

    # Load ground truth
    if not gt_path.exists():
        console.print("[red]Ground truth not found. Run step 1 first.[/red]")
        return {}

    with open(gt_path, encoding="utf-8") as f:
        all_ground_truths = json.load(f)

    # Load extracted files
    extracted_files = sorted(extracted_dir.glob("*.json"))
    if not extracted_files:
        console.print("[red]No extracted files found. Run step 2 first.[/red]")
        return {}

    console.print("\n[bold green]" + "=" * 58)
    console.print(" Surgical Report Assistant")
    console.print(" step 3 — Evaluation Framework")
    console.print("[bold green]""=" * 58 + "[/bold green]")
    console.print(f"\n  [cyan]Reports to evaluate:[/cyan] {len(extracted_files)}")
    console.print(f"  [cyan]Ground truth entries:[/cyan] {len(all_ground_truths)}\n")

    report_evaluations = []
    skipped = []

    for ext_file in extracted_files:
        procedure_id = ext_file.stem

        if procedure_id not in all_ground_truths:
            skipped.append(procedure_id)
            continue

        with open(ext_file, encoding="utf-8") as f:
            extracted = json.load(f)

        gt = all_ground_truths[procedure_id]

        evaluation = evaluate_single_report(
            procedure_id=procedure_id,
            extracted=extracted,
            ground_truth=gt,
        )
        report_evaluations.append(evaluation)

    if not report_evaluations:
        console.print("[red]No reports could be evaluated.[/red]")
        return {}

    # Aggregate and display results
    aggregated = _aggregate_results(report_evaluations)
    _print_evaluation_report(report_evaluations, aggregated)
    _save_results(report_evaluations, aggregated, eval_dir)

    return aggregated


# ── Aggregation ───────────────────────────────────────────────────────────────

def _aggregate_results(evaluations: list) -> dict:
    """
    Aggregates individual report evaluations into dataset-level metrics.
    Breaks down by procedure type, report style, and field.
    """
    total_reports = len(evaluations)
    overall_accuracy = sum(e.accuracy for e in evaluations) / total_reports
    avg_confidence = sum(e.overall_confidence for e in evaluations) / total_reports
    total_hallucinations = sum(e.hallucination_count for e in evaluations)
    total_false_negatives = sum(e.false_negative_count for e in evaluations)

    # Per-procedure breakdown
    procedure_groups = {}
    for e in evaluations:
        pt = e.procedure_type
        if pt not in procedure_groups:
            procedure_groups[pt] = []
        procedure_groups[pt].append(e.accuracy)

    procedure_accuracy = {
        pt: sum(accs) / len(accs)
        for pt, accs in procedure_groups.items()
    }

    # Per-style breakdown
    style_groups = {}
    for e in evaluations:
        style = e.report_style
        if style not in style_groups:
            style_groups[style] = []
        style_groups[style].append(e.accuracy)

    style_accuracy = {
        style: sum(accs) / len(accs)
        for style, accs in style_groups.items()
    }

    # Per-section breakdown (across all reports)
    section_totals = {}
    for e in evaluations:
        for section, acc in e.section_accuracies.items():
            if section not in section_totals:
                section_totals[section] = []
            section_totals[section].append(acc)

    section_accuracy = {
        section: sum(accs) / len(accs)
        for section, accs in section_totals.items()
    }

    # Per-field breakdown — find worst performing fields
    field_totals = {}
    for e in evaluations:
        for fr in e.field_results:
            key = f"{fr.section}.{fr.field_name}"
            if key not in field_totals:
                field_totals[key] = {"correct": 0, "total": 0}
            field_totals[key]["total"] += 1
            if fr.is_correct:
                field_totals[key]["correct"] += 1

    field_accuracy = {
        field: scores["correct"] / scores["total"]
        for field, scores in field_totals.items()
        if scores["total"] > 0
    }

    # Confidence calibration
    # Group by confidence bucket and measure actual accuracy
    calibration = _compute_calibration(evaluations)

    # Hallucination analysis
    hallucination_fields = {}
    for e in evaluations:
        for fr in e.field_results:
            if fr.match_type == "hallucination":
                key = f"{fr.section}.{fr.field_name}"
                hallucination_fields[key] = hallucination_fields.get(key, 0) + 1

    return {
        "total_reports": total_reports,
        "overall_accuracy": overall_accuracy,
        "avg_confidence": avg_confidence,
        "total_hallucinations": total_hallucinations,
        "total_false_negatives": total_false_negatives,
        "hallucination_rate": total_hallucinations / (total_reports * len(FIELD_MAP)),
        "procedure_accuracy": procedure_accuracy,
        "style_accuracy": style_accuracy,
        "section_accuracy": section_accuracy,
        "field_accuracy": field_accuracy,
        "calibration": calibration,
        "hallucination_fields": hallucination_fields,
    }


def _compute_calibration(evaluations: list) -> dict:
    """
    Confidence calibration analysis.

    Groups field results by confidence bucket and measures
    actual accuracy within each bucket.

    A well-calibrated model should have:
    - ~90% accuracy when confidence = 0.9
    - ~70% accuracy when confidence = 0.7
    - etc.
    """
    buckets = {
        "0.9-1.0": {"correct": 0, "total": 0},
        "0.8-0.9": {"correct": 0, "total": 0},
        "0.7-0.8": {"correct": 0, "total": 0},
        "0.5-0.7": {"correct": 0, "total": 0},
        "0.0-0.5": {"correct": 0, "total": 0},
    }

    for e in evaluations:
        for fr in e.field_results:
            if fr.confidence is None:
                continue

            conf = fr.confidence
            if conf >= 0.9:
                bucket = "0.9-1.0"
            elif conf >= 0.8:
                bucket = "0.8-0.9"
            elif conf >= 0.7:
                bucket = "0.7-0.8"
            elif conf >= 0.5:
                bucket = "0.5-0.7"
            else:
                bucket = "0.0-0.5"

            buckets[bucket]["total"] += 1
            if fr.is_correct:
                buckets[bucket]["correct"] += 1

    return {
        bucket: {
            "accuracy": (
                scores["correct"] / scores["total"]
                if scores["total"] > 0 else None
            ),
            "sample_size": scores["total"],
        }
        for bucket, scores in buckets.items()
    }


# ── Display ───────────────────────────────────────────────────────────────────

def _print_evaluation_report(
    evaluations: list,
    aggregated: dict,
) -> None:
    """Prints a comprehensive rich evaluation report to console."""

    # ── Overall Summary ──
    console.print(f"\n[bold green]{'=' * 58}[/bold green]")
    console.print("[bold green] Evaluation Results[/bold green]")
    console.print(f"[bold green]{'=' * 58}[/bold green]\n")

    summary_table = Table(show_header=True, header_style="bold cyan")
    summary_table.add_column("Metric", style="bold", width=35)
    summary_table.add_column("Value", width=20)

    def accuracy_colour(acc):
        if acc >= 0.85:
            return f"[green]{acc:.1%}[/green]"
        elif acc >= 0.70:
            return f"[yellow]{acc:.1%}[/yellow]"
        else:
            return f"[red]{acc:.1%}[/red]"

    summary_table.add_row(
        "Reports evaluated",
        str(aggregated["total_reports"])
    )
    summary_table.add_row(
        "Overall field accuracy",
        accuracy_colour(aggregated["overall_accuracy"])
    )
    summary_table.add_row(
        "Average confidence",
        f"{aggregated['avg_confidence']:.3f}"
    )
    summary_table.add_row(
        "Total hallucinations",
        f"[red]{aggregated['total_hallucinations']}[/red]"
        if aggregated["total_hallucinations"] > 0
        else "[green]0[/green]"
    )
    summary_table.add_row(
        "Hallucination rate",
        f"{aggregated['hallucination_rate']:.2%}"
    )
    summary_table.add_row(
        "Total false negatives",
        str(aggregated["total_false_negatives"])
    )

    console.print(summary_table)

    # ── Section Accuracy ──
    console.print("\n[bold cyan]Section-Level Accuracy[/bold cyan]")
    section_table = Table(show_header=True, header_style="bold")
    section_table.add_column("Section", style="bold", width=28)
    section_table.add_column("Accuracy", width=12)
    section_table.add_column("Signal", width=20)

    section_order = [
        "procedure", "diagnoses", "findings",
        "implants", "technique", "outcomes", "documentation_quality"
    ]

    for section in section_order:
        acc = aggregated["section_accuracy"].get(section, 0)
        bar_length = int(acc * 15)
        bar = "█" * bar_length + "░" * (15 - bar_length)
        section_table.add_row(
            section,
            accuracy_colour(acc),
            f"[cyan]{bar}[/cyan]",
        )

    console.print(section_table)

    # ── Procedure Type Breakdown ──
    console.print("\n[bold cyan]Accuracy by Procedure Type[/bold cyan]")
    proc_table = Table(show_header=True, header_style="bold")
    proc_table.add_column("Procedure", style="bold", width=35)
    proc_table.add_column("Accuracy", width=12)

    for proc, acc in aggregated["procedure_accuracy"].items():
        proc_table.add_row(proc, accuracy_colour(acc))

    console.print(proc_table)

    # ── Report Style Breakdown ──
    console.print("\n[bold cyan]Accuracy by Report Style[/bold cyan]")
    style_table = Table(show_header=True, header_style="bold")
    style_table.add_column("Style", style="bold", width=20)
    style_table.add_column("Accuracy", width=12)
    style_table.add_column("Interpretation", width=30)

    style_interpretations = {
        "detailed": "Expected high — full documentation",
        "brief": "Expected medium — some fields sparse",
        "poor_quality": "Expected low — missing fields",
    }

    for style, acc in sorted(aggregated["style_accuracy"].items()):
        interp = style_interpretations.get(style, "")
        style_table.add_row(style, accuracy_colour(acc), interp)

    console.print(style_table)

    # ── Confidence Calibration ──
    console.print("\n[bold cyan]Confidence Calibration[/bold cyan]")
    cal_table = Table(show_header=True, header_style="bold")
    cal_table.add_column("Confidence Bucket", style="bold", width=22)
    cal_table.add_column("Actual Accuracy", width=18)
    cal_table.add_column("Sample Size", width=14)
    cal_table.add_column("Calibration", width=18)

    for bucket, data in aggregated["calibration"].items():
        acc = data["accuracy"]
        n = data["sample_size"]

        if acc is None:
            cal_table.add_row(bucket, "N/A", str(n), "insufficient data")
            continue

        # Parse bucket midpoint for calibration assessment
        bucket_mid = float(bucket.split("-")[0]) + 0.05
        diff = abs(acc - bucket_mid)

        if diff <= 0.10:
            calibration_label = "[green]well calibrated[/green]"
        elif diff <= 0.20:
            calibration_label = "[yellow]slightly off[/yellow]"
        else:
            calibration_label = "[red]poorly calibrated[/red]"

        cal_table.add_row(
            bucket,
            accuracy_colour(acc),
            str(n),
            calibration_label,
        )

    console.print(cal_table)

    # ── Worst Performing Fields ──
    console.print("\n[bold cyan]Lowest Accuracy Fields (Bottom 8)[/bold cyan]")
    field_table = Table(show_header=True, header_style="bold")
    field_table.add_column("Field", style="bold", width=40)
    field_table.add_column("Accuracy", width=12)

    sorted_fields = sorted(
        aggregated["field_accuracy"].items(),
        key=lambda x: x[1],
    )[:8]

    for field, acc in sorted_fields:
        field_table.add_row(field, accuracy_colour(acc))

    console.print(field_table)

    # ── Hallucination Report ──
    if aggregated["hallucination_fields"]:
        console.print("\n[bold red]Hallucination Report[/bold red]")
        hal_table = Table(show_header=True, header_style="bold red")
        hal_table.add_column("Field", style="bold", width=40)
        hal_table.add_column("Count", width=10)
        hal_table.add_column("Risk", width=15)

        high_stakes_fields = {
            "implants.manufacturer", "implants.system",
            "implants.fixation_method", "technique.navigation_or_robotics_used",
            "technique.alignment_technique", "technique.bone_defect_managed",
            "outcomes.intraoperative_complications",
        }

        for field, count in sorted(
            aggregated["hallucination_fields"].items(),
            key=lambda x: x[1],
            reverse=True,
        ):
            risk = (
                "[red]HIGH — clinical field[/red]"
                if field in high_stakes_fields
                else "[yellow]MEDIUM[/yellow]"
            )
            hal_table.add_row(field, str(count), risk)

        console.print(hal_table)
    else:
        console.print(
            "\n[bold green]✓ No hallucinations detected[/bold green]"
        )

    # ── Key Findings Panel ──
    findings = _generate_key_findings(aggregated)
    console.print(
        Panel(
            findings,
            title="[bold]Key Findings & Recommendations[/bold]",
            border_style="cyan",
        )
    )


def _generate_key_findings(aggregated: dict) -> str:
    """
    Generates a human-readable key findings summary.
    This is what you would include in a product report or portfolio write-up.
    """
    lines = []

    overall = aggregated["overall_accuracy"]
    if overall >= 0.85:
        lines.append(f"✓ Strong overall extraction accuracy: {overall:.1%}")
    elif overall >= 0.70:
        lines.append(f"△ Moderate overall accuracy: {overall:.1%} — room for improvement")
    else:
        lines.append(f"✗ Low overall accuracy: {overall:.1%} — prompt revision needed")

    # Best and worst sections
    section_acc = aggregated["section_accuracy"]
    best_section = max(section_acc, key=section_acc.get)
    worst_section = min(section_acc, key=section_acc.get)
    lines.append(
        f"✓ Best section: {best_section} ({section_acc[best_section]:.1%})"
    )
    lines.append(
        f"△ Weakest section: {worst_section} ({section_acc[worst_section]:.1%})"
    )

    # Style insight
    style_acc = aggregated["style_accuracy"]
    if "poor_quality" in style_acc and "detailed" in style_acc:
        gap = style_acc["detailed"] - style_acc["poor_quality"]
        lines.append(
            f"△ Quality gap: detailed reports extract {gap:.1%} better "
            f"than poor quality reports"
        )

    # Hallucination insight
    hal_rate = aggregated["hallucination_rate"]
    if hal_rate == 0:
        lines.append("✓ Zero hallucinations detected across all reports")
    elif hal_rate < 0.02:
        lines.append(f"△ Low hallucination rate: {hal_rate:.2%} — acceptable for decision support")
    else:
        lines.append(f"✗ Hallucination rate {hal_rate:.2%} — requires human review trigger")

    # Recommendation
    lines.append("")
    lines.append("Recommendations:")
    if section_acc.get("implants", 0) < 0.80:
        lines.append("  → Strengthen implant extraction prompt with more examples")
    if section_acc.get("technique", 0) < 0.80:
        lines.append("  → Add alignment technique normalisation examples to prompt")
    if hal_rate > 0.02:
        lines.append("  → Add low-confidence threshold: flag for human review if < 0.70")
    lines.append("  → Consider GPT-4o comparison to quantify model quality gap")

    return "\n".join(lines)


# ── Save Results ──────────────────────────────────────────────────────────────

def _save_results(
    evaluations: list,
    aggregated: dict,
    eval_dir: Path,
) -> None:
    """
    Saves full evaluation results to JSON and
    a human-readable text report.
    """
    # Full JSON results
    results_data = {
        "evaluation_timestamp": datetime.now().isoformat(),
        "aggregated": aggregated,
        "per_report": [
            {
                "procedure_id": e.procedure_id,
                "procedure_type": e.procedure_type,
                "report_style": e.report_style,
                "model_used": e.model_used,
                "overall_confidence": e.overall_confidence,
                "accuracy": e.accuracy,
                "correct_fields": e.correct_fields,
                "total_fields": e.total_fields,
                "hallucination_count": e.hallucination_count,
                "false_negative_count": e.false_negative_count,
                "section_accuracies": e.section_accuracies,
                "field_results": [asdict(fr) for fr in e.field_results],
            }
            for e in evaluations
        ],
    }

    results_path = eval_dir / "evaluation_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2)

    console.print(f"\n  [bold]Full results saved to:[/bold] {results_path}")

    # Human-readable summary report
    report_path = eval_dir / "evaluation_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Surgical Report Assistant\n")
        f.write("Evaluation Report — step 3\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write("=" * 58 + "\n\n")
        f.write(f"Overall Accuracy:      {aggregated['overall_accuracy']:.1%}\n")
        f.write(f"Average Confidence:    {aggregated['avg_confidence']:.3f}\n")
        f.write(f"Hallucination Rate:    {aggregated['hallucination_rate']:.2%}\n")
        f.write(f"Total Reports:         {aggregated['total_reports']}\n\n")
        f.write("Section Accuracies:\n")
        for section, acc in aggregated["section_accuracy"].items():
            f.write(f"  {section:<30} {acc:.1%}\n")
        f.write("\nProcedure Accuracies:\n")
        for proc, acc in aggregated["procedure_accuracy"].items():
            f.write(f"  {proc:<35} {acc:.1%}\n")
        f.write("\nStyle Accuracies:\n")
        for style, acc in aggregated["style_accuracy"].items():
            f.write(f"  {style:<20} {acc:.1%}\n")

    console.print(f"  [bold]Text report saved to:[/bold]  {report_path}\n")


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = load_config()
    run_evaluation(config)
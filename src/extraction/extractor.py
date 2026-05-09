"""
Surgical Report Assistant
step 2: LLM Extraction Pipeline
Domain: Orthopaedic Surgery (TKR / THR / UKR)

Reads each synthetic operative report and extracts structured
clinical data as validated JSON with confidence scores.

Supports multiple models for comparison:
  - llama3.1 (local, free, via Ollama)
  - gpt-4o (OpenAI API)
  - claude-sonnet-4-5 (Anthropic API)

Author: S Xie
"""

import json
import yaml
import re
import os
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import Optional
import ollama
from rich.console import Console
from rich.progress import track
from rich.table import Table

console = Console()

PROMPT_VERSION = "v1.0"


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_extraction_prompt(path: str = "prompts/extraction_prompt.txt") -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


# ── Extraction Result Schema ──────────────────────────────────────────────────

@dataclass
class ExtractionResult:
    """
    Wraps the raw LLM extraction output with metadata.
    Separates successful extractions from failures for
    clean downstream handling in evaluation (M3).
    """
    procedure_id: str
    model_used: str
    extraction_timestamp: str
    prompt_version: str
    success: bool
    extracted_data: Optional[dict]
    raw_response: str
    error_message: Optional[str]
    overall_confidence: Optional[float]


# ── JSON Parser ───────────────────────────────────────────────────────────────

def parse_llm_response(raw_response: str) -> Optional[dict]:
    """
    Robustly parses JSON from LLM response.

    LLMs sometimes wrap JSON in markdown code blocks or add
    commentary before/after. This handles all common cases.
    """

    # Strategy 1: Direct parse — clean JSON response
    try:
        return json.loads(raw_response.strip())
    except json.JSONDecodeError:
        pass

    # Strategy 2: Extract from markdown code block
    # Handles ```json ... ``` and ``` ... ```
    code_block_pattern = r"```(?:json)?\s*([\s\S]*?)\s*```"
    matches = re.findall(code_block_pattern, raw_response)
    for match in matches:
        try:
            return json.loads(match.strip())
        except json.JSONDecodeError:
            continue

    # Strategy 3: Find outermost { } block
    # Handles cases where LLM adds text before or after JSON
    brace_pattern = r"\{[\s\S]*\}"
    matches = re.findall(brace_pattern, raw_response)
    for match in matches:
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue

    # All strategies failed
    return None


# ── Schema Validator ──────────────────────────────────────────────────────────

def validate_and_clean(extracted: dict, procedure_id: str) -> dict:
    """
    Validates extracted JSON against expected schema.
    Fills missing top-level sections with null defaults.
    Adds flags for unexpected or missing values.
    Ensures the output is always a complete, consistent structure.
    """
    required_sections = [
        "procedure",
        "diagnoses",
        "findings",
        "implants",
        "technique",
        "outcomes",
        "documentation_quality",
    ]

    flags = []

    # Ensure all top-level sections exist
    for section in required_sections:
        if section not in extracted:
            extracted[section] = {}
            flags.append(f"missing_section:{section}")

    # Ensure confidence scores exist in each section
    for section in required_sections:
        if "confidence" not in extracted[section]:
            extracted[section]["confidence"] = 0.5
            flags.append(f"missing_confidence:{section}")

    # Validate implant manufacturer normalisation
    valid_manufacturers = ["Stryker", "Zimmer Biomet", "Smith+Nephew", None]
    manufacturer = extracted.get("implants", {}).get("manufacturer")
    if manufacturer not in valid_manufacturers:
        flags.append(f"non_standard_manufacturer:{manufacturer}")

    # Validate alignment technique normalisation
    valid_alignments = [
        "mechanical alignment",
        "kinematic alignment",
        "anatomic alignment",
        "restricted kinematic alignment",
        None,
    ]
    alignment = extracted.get("technique", {}).get("alignment_technique")
    if alignment not in valid_alignments:
        flags.append(f"non_standard_alignment:{alignment}")

    # Validate documentation quality score range
    doc_score = extracted.get("documentation_quality", {}).get("score")
    if doc_score is not None:
        if not isinstance(doc_score, int) or not (1 <= doc_score <= 10):
            extracted["documentation_quality"]["score"] = None
            flags.append("invalid_quality_score")

    # Add any new flags to existing flags
    existing_flags = extracted.get("documentation_quality", {}).get("flags", [])
    extracted["documentation_quality"]["flags"] = existing_flags + flags

    return extracted


def compute_overall_confidence(extracted: dict) -> float:
    """
    Computes overall extraction confidence as weighted average
    of section-level confidence scores.

    Implants and technique are weighted higher because they are
    the most valuable and most error-prone fields for this use case.
    """
    weights = {
        "procedure": 1.0,
        "diagnoses": 1.0,
        "findings": 0.8,
        "implants": 1.5,        # highest weight — most valuable field
        "technique": 1.3,       # high weight — navigation/alignment critical
        "outcomes": 1.0,
        "documentation_quality": 0.7,
    }

    total_weight = 0.0
    weighted_sum = 0.0

    for section, weight in weights.items():
        confidence = extracted.get(section, {}).get("confidence")
        if confidence is not None:
            weighted_sum += confidence * weight
            total_weight += weight

    if total_weight == 0:
        return 0.0

    return round(weighted_sum / total_weight, 3)


# ── Core Extractor ────────────────────────────────────────────────────────────

def extract_single_report(
    report_text: str,
    procedure_id: str,
    system_prompt: str,
    model: str = "llama3.1",
) -> ExtractionResult:
    """
    Extracts structured data from a single operative report.

    Sends the report to the LLM with the extraction prompt,
    parses the JSON response, validates the schema, and
    returns a complete ExtractionResult.
    """
    timestamp = datetime.now().isoformat()

    # Build the user message
    user_message = f"""Extract structured data from this operative report.
Return ONLY valid JSON — no commentary, no markdown, no explanation.

OPERATIVE REPORT:
{report_text}"""

    try:
        # Call Ollama
        response = ollama.chat(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_message,
                },
            ],
            options={
                "temperature": 0.0,     # deterministic extraction
                "num_predict": 1500,
            },
        )

        raw_response = response["message"]["content"]

        # Parse JSON from response
        extracted = parse_llm_response(raw_response)

        if extracted is None:
            return ExtractionResult(
                procedure_id=procedure_id,
                model_used=model,
                extraction_timestamp=timestamp,
                prompt_version=PROMPT_VERSION,
                success=False,
                extracted_data=None,
                raw_response=raw_response,
                error_message="JSON parsing failed — all strategies exhausted",
                overall_confidence=None,
            )

        # Validate and clean
        extracted = validate_and_clean(extracted, procedure_id)

        # Compute overall confidence
        overall_confidence = compute_overall_confidence(extracted)

        return ExtractionResult(
            procedure_id=procedure_id,
            model_used=model,
            extraction_timestamp=timestamp,
            prompt_version=PROMPT_VERSION,
            success=True,
            extracted_data=extracted,
            raw_response=raw_response,
            error_message=None,
            overall_confidence=overall_confidence,
        )

    except Exception as e:
        return ExtractionResult(
            procedure_id=procedure_id,
            model_used=model,
            extraction_timestamp=timestamp,
            prompt_version=PROMPT_VERSION,
            success=False,
            extracted_data=None,
            raw_response="",
            error_message=str(e),
            overall_confidence=None,
        )


# ── Batch Pipeline ────────────────────────────────────────────────────────────

def run_extraction_pipeline(
    config: dict,
    model: Optional[str] = None,
) -> dict:
    """
    Runs the full extraction pipeline over all reports in data/raw/.

    For each report:
      1. Loads the report text
      2. Extracts structured data via LLM
      3. Saves individual JSON to data/extracted/
      4. Collects summary statistics

    Returns a summary dict for reporting.
    """
    raw_dir = Path(config["paths"]["raw_reports"])
    extracted_dir = Path(config["paths"]["extracted"])
    extracted_dir.mkdir(parents=True, exist_ok=True)

    model = model or config["models"]["local"]
    system_prompt = load_extraction_prompt()

    # Get all report files sorted
    report_files = sorted(raw_dir.glob("*.txt"))

    if not report_files:
        console.print("[red]No report files found in data/raw/[/red]")
        return {}

    console.print("\n[bold green]" + "=" * 58)
    console.print(" Surgical Report Assistant")
    console.print(" step 2 — LLM Extraction Pipeline")
    console.print("[bold green]""=" * 58 + "[/bold green]")
    console.print(f"\n  [cyan]Model:[/cyan]    {model}")
    console.print(f"  [cyan]Reports:[/cyan]  {len(report_files)} files found")
    console.print(f"  [cyan]Output:[/cyan]   data/extracted/\n")

    results = []
    failed = []

    for report_file in track(report_files, description="  Extracting reports..."):
        procedure_id = report_file.stem
        report_text = report_file.read_text(encoding="utf-8")

        result = extract_single_report(
            report_text=report_text,
            procedure_id=procedure_id,
            system_prompt=system_prompt,
            model=model,
        )

        if result.success:
            # Build full output document
            output = {
                "procedure_id": procedure_id,
                "extraction_metadata": {
                    "model_used": result.model_used,
                    "extraction_timestamp": result.extraction_timestamp,
                    "prompt_version": result.prompt_version,
                    "overall_confidence": result.overall_confidence,
                },
                **result.extracted_data,
            }

            # Save to data/extracted/
            out_file = extracted_dir / f"{procedure_id}.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(output, f, indent=2)

            results.append(result)

        else:
            failed.append({
                "procedure_id": procedure_id,
                "error": result.error_message,
            })
            console.print(
                f"\n  [red]✗ Failed: {procedure_id} — {result.error_message}[/red]"
            )

    # Print summary
    summary = _print_extraction_summary(results, failed, model)
    return summary


# ── Summary & Reporting ───────────────────────────────────────────────────────

def _print_extraction_summary(
    results: list,
    failed: list,
    model: str,
) -> dict:
    """Prints a rich summary table of extraction results."""

    total = len(results) + len(failed)
    success_rate = len(results) / total * 100 if total > 0 else 0

    confidences = [r.overall_confidence for r in results if r.overall_confidence]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0

    # Confidence distribution
    high_conf = sum(1 for c in confidences if c >= 0.85)
    med_conf = sum(1 for c in confidences if 0.70 <= c < 0.85)
    low_conf = sum(1 for c in confidences if c < 0.70)

    console.print(f"\n[bold green]{'=' * 58}[/bold green]")
    console.print("[bold green] Extraction Complete[/bold green]")
    console.print(f"[bold green]{'=' * 58}[/bold green]\n")

    # Results table
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value")

    table.add_row("Model", model)
    table.add_row("Total reports", str(total))
    table.add_row("Successful", f"[green]{len(results)}[/green]")
    table.add_row("Failed", f"[red]{len(failed)}[/red]" if failed else "0")
    table.add_row("Success rate", f"{success_rate:.1f}%")
    table.add_row("Avg confidence", f"{avg_confidence:.3f}")
    table.add_row("High confidence (≥0.85)", str(high_conf))
    table.add_row("Medium confidence (0.70–0.85)", str(med_conf))
    table.add_row("Low confidence (<0.70)", str(low_conf))

    console.print(table)

    if failed:
        console.print("\n[bold red]Failed extractions:[/bold red]")
        for f in failed:
            console.print(f"  ✗ {f['procedure_id']}: {f['error']}")

    console.print(f"\n  [bold]Extracted JSON saved to:[/bold] data/extracted/\n")

    return {
        "total": total,
        "successful": len(results),
        "failed": len(failed),
        "success_rate": success_rate,
        "avg_confidence": avg_confidence,
        "model": model,
    }


# ── Inspection Utility ────────────────────────────────────────────────────────

def inspect_extraction(procedure_id: str) -> None:
    """
    Pretty-prints a single extraction result for manual inspection.
    Useful for prompt debugging and quality checking.

    Usage:
        python -c "from src.extraction.extractor import inspect_extraction;
                   inspect_extraction('TKR-001')"
    """
    extracted_dir = Path("data/extracted")
    file_path = extracted_dir / f"{procedure_id}.json"

    if not file_path.exists():
        console.print(f"[red]No extraction found for {procedure_id}[/red]")
        return

    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)

    console.print(f"\n[bold cyan]Extraction: {procedure_id}[/bold cyan]")
    console.print(f"[cyan]Model:[/cyan] {data['extraction_metadata']['model_used']}")
    console.print(
        f"[cyan]Overall confidence:[/cyan] "
        f"{data['extraction_metadata']['overall_confidence']}"
    )

    # Section by section display
    sections = [
        "procedure", "diagnoses", "findings",
        "implants", "technique", "outcomes", "documentation_quality"
    ]

    for section in sections:
        if section in data:
            console.print(f"\n[bold yellow]{section.upper()}[/bold yellow]")
            section_data = data[section]
            for key, value in section_data.items():
                if key != "confidence":
                    console.print(f"  {key}: {value}")
            conf = section_data.get("confidence", "N/A")
            console.print(f"  [dim]confidence: {conf}[/dim]")


def compare_with_ground_truth(procedure_id: str) -> None:
    """
    Side-by-side comparison of extracted data vs ground truth.
    Useful for manual quality checking before running full evaluation.

    Usage:
        python -c "from src.extraction.extractor import compare_with_ground_truth;
                   compare_with_ground_truth('TKR-001')"
    """
    extracted_path = Path("data/extracted") / f"{procedure_id}.json"
    gt_path = Path("data/evaluation") / "ground_truth.json"

    if not extracted_path.exists():
        console.print(f"[red]No extraction found for {procedure_id}[/red]")
        return

    if not gt_path.exists():
        console.print("[red]Ground truth file not found[/red]")
        return

    with open(extracted_path, encoding="utf-8") as f:
        extracted = json.load(f)

    with open(gt_path, encoding="utf-8") as f:
        all_gt = json.load(f)

    if procedure_id not in all_gt:
        console.print(f"[red]No ground truth found for {procedure_id}[/red]")
        return

    gt = all_gt[procedure_id]

    console.print(f"\n[bold cyan]Side-by-Side: {procedure_id}[/bold cyan]\n")

    # Key field comparisons
    comparisons = [
        ("Procedure type",
         extracted.get("procedure", {}).get("type"),
         gt.get("procedure_type")),

        ("Approach",
         extracted.get("procedure", {}).get("approach"),
         gt.get("approach")),

        ("Preop diagnosis",
         extracted.get("diagnoses", {}).get("preoperative"),
         gt.get("primary_diagnosis_preop")),

        ("Implant manufacturer",
         extracted.get("implants", {}).get("manufacturer"),
         gt.get("implant_manufacturer")),

        ("Implant system",
         extracted.get("implants", {}).get("system"),
         gt.get("implant_system")),

        ("Fixation method",
         extracted.get("implants", {}).get("fixation_method"),
         gt.get("fixation_method")),

        ("Navigation used",
         extracted.get("technique", {}).get("navigation_or_robotics_used"),
         gt.get("navigation_or_robotics_used")),

        ("Alignment technique",
         extracted.get("technique", {}).get("alignment_technique"),
         gt.get("alignment_technique")),

        ("Blood loss (ml)",
         extracted.get("outcomes", {}).get("estimated_blood_loss_ml"),
         gt.get("estimated_blood_loss_ml")),

        ("Drain placed",
         extracted.get("outcomes", {}).get("drain_placed"),
         gt.get("drain_placed")),

        ("Quality score",
         extracted.get("documentation_quality", {}).get("score"),
         gt.get("documentation_quality_score")),
    ]

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Field", style="bold", width=25)
    table.add_column("Extracted", width=30)
    table.add_column("Ground Truth", width=30)
    table.add_column("Match", width=8)

    for field_name, extracted_val, gt_val in comparisons:
        match = str(extracted_val).lower() == str(gt_val).lower()
        match_symbol = "[green]✓[/green]" if match else "[red]✗[/red]"
        table.add_row(
            field_name,
            str(extracted_val) if extracted_val is not None else "[dim]null[/dim]",
            str(gt_val) if gt_val is not None else "[dim]null[/dim]",
            match_symbol,
        )

    console.print(table)


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = load_config()
    summary = run_extraction_pipeline(config)
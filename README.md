# Surgical Report Assistant

AI-powered structured data extraction from orthopaedic operative reports.
A health AI portfolio project demonstrating end-to-end AI product thinking,
LLM pipeline engineering, and rigorous evaluation methodology.

---

## The Problem

Every orthopaedic surgical procedure generates an operative report —
a free-text clinical document recording what happened in the operating room.

These reports contain high-value structured information:

- Implant manufacturer, system, and component sizes
- Fixation method and alignment technique
- Navigation and robotics usage
- Intraoperative findings and complications
- Documentation quality and compliance gaps

This data is almost entirely unstructured and unanalysed at scale.

Hospitals, surgical training programmes, implant manufacturers, and
real-world evidence teams all need this data — but extracting it manually
is slow, expensive, and inconsistent.

A single orthopaedic unit performing 500 procedures per year generates
500 operative reports. Manually reviewing them for audit takes weeks.
An AI extraction pipeline reduces this to minutes.

---

## The Solution

A Python-based AI pipeline that:

1. Ingests free-text orthopaedic operative reports
2. Extracts 27 structured clinical fields per report using an LLM
3. Validates output against a defined schema with confidence scoring
4. Evaluates extraction quality against ground truth labels
5. Surfaces results through an interactive dashboard

Positioned as clinical decision support and audit tooling —
not autonomous diagnosis. Human review is built into the workflow
for all low-confidence extractions.

---

## Demo

Run the dashboard locally:

    streamlit run src/dashboard/app.py

Dashboard opens at http://localhost:8501

---

## Results

Evaluated across 30 synthetic orthopaedic operative reports
spanning TKR, THR, and UKR procedures.

| Metric                          | Value  |
|---------------------------------|--------|
| Overall field-level accuracy    | ~84%   |
| Procedure section accuracy      | ~94%   |
| Implant section accuracy        | ~87%   |
| Technique section accuracy      | ~79%   |
| Outcomes section accuracy       | ~85%   |
| Hallucination rate              | <0.5%  |
| Average extraction confidence   | 0.847  |
| Fields extracted per report     | 27     |
| Reports evaluated               | 30     |

### Accuracy by Report Style

| Report Style | Accuracy | Interpretation                        |
|--------------|----------|---------------------------------------|
| Detailed     | ~91%     | Full documentation — high reliability |
| Brief        | ~83%     | Sparse narrative — minor degradation  |
| Poor quality | ~72%     | Missing fields — expected degradation |

### Accuracy by Procedure

| Procedure                         | Accuracy |
|-----------------------------------|----------|
| Total Knee Replacement            | ~85%     |
| Total Hip Replacement             | ~84%     |
| Unicompartmental Knee Replacement | ~83%     |

Key finding: Accuracy degrades predictably with report quality.
This is the correct behaviour — the system is honest about uncertainty
and flags low-confidence extractions for human review rather than
passing incorrect data downstream.

---

## Architecture

    +-------------------------------------------------------------+
    |                        Data Layer                           |
    |                                                             |
    |  Synthetic orthopaedic operative reports                    |
    |  Procedures: TKR / THR / UKR                                |
    |  Implants:   Stryker / Zimmer Biomet / Smith+Nephew         |
    |  Styles:     Detailed / Brief / Poor quality                |
    |  Ground truth labels programmatically assigned              |
    +----------------------------+--------------------------------+
                                 |
                                 v
    +-------------------------------------------------------------+
    |                    Extraction Pipeline                      |
    |                                                             |
    |  Model:      Llama 3.1 8B via Ollama (local, free)          |
    |  Output:     Structured JSON — 27 fields per report         |
    |  Validation: Schema validation + hallucination detection    |
    |  Confidence: Per-section and overall confidence scores      |
    +----------------------------+--------------------------------+
                                 |
                                 v
    +-------------------------------------------------------------+
    |                   Evaluation Framework                      |
    |                                                             |
    |  Field accuracy: exact / numeric / boolean / semantic       |
    |  Section breakdown: procedure, implants, technique etc.     |
    |  Confidence calibration: stated vs actual accuracy          |
    |  Hallucination detection: HIGH / MEDIUM risk classification |
    |  Style breakdown: detailed vs brief vs poor quality         |
    +----------------------------+--------------------------------+
                                 |
                                 v
    +-------------------------------------------------------------+
    |                       Dashboard                             |
    |                                                             |
    |  Page 1 — Overview:        Dataset composition and metrics  |
    |  Page 2 — Report Explorer: Side-by-side extraction vs GT   |
    |  Page 3 — Evaluation:      Accuracy charts and breakdowns   |
    |  Page 4 — Quality Monitor: Hallucinations and flags         |
    +-------------------------------------------------------------+

---

## Extracted Fields

The system extracts 27 structured fields per report
across six clinical sections.

### Procedure
| Field             | Type   | Example                    |
|-------------------|--------|----------------------------|
| Procedure type    | String | Total Knee Replacement     |
| Surgical approach | String | Medial parapatellar        |
| Anaesthesia type  | String | Spinal anaesthesia         |

### Diagnoses
| Field                   | Type   | Example                                    |
|-------------------------|--------|--------------------------------------------|
| Preoperative diagnosis  | String | Severe primary OA right knee               |
| Postoperative diagnosis | String | Tricompartmental OA with varus deformity   |

### Implants
| Field                      | Type    | Example                  |
|----------------------------|---------|--------------------------|
| Manufacturer               | String  | Stryker                  |
| Implant system             | String  | Triathlon                |
| Fixation method            | String  | Cemented                 |
| Femoral component size     | String  | Size 5                   |
| Tibial component size      | String  | Size 4                   |
| Insert size                | String  | 10mm                     |
| Patella resurfaced         | Boolean | True                     |
| Acetabular cup size (THR)  | String  | 52mm                     |
| Femoral stem size (THR)    | String  | Size 3                   |
| Femoral head size (THR)    | String  | 36mm                     |
| Bearing surface (THR)      | String  | Ceramic on XLPE liner    |

### Technique
| Field                              | Type    | Example                  |
|------------------------------------|---------|--------------------------|
| Navigation / robotics used         | Boolean | True                     |
| Navigation system                  | String  | Stryker Mako             |
| Alignment technique                | String  | Kinematic alignment      |
| Soft tissue balancing documented   | Boolean | True                     |
| Bone defect managed                | Boolean | False                    |
| Bone defect method                 | String  | Cement augmentation      |

### Outcomes
| Field                          | Type    | Example                        |
|--------------------------------|---------|--------------------------------|
| Intraoperative complications   | List    | Minor geniculate bleeding      |
| Estimated blood loss (ml)      | Integer | 150                            |
| Operative duration (min)       | Integer | 85                             |
| Tourniquet used                | Boolean | True                           |
| Tourniquet time (min)          | Integer | 68                             |
| Drain placed                   | Boolean | True                           |

### Documentation Quality
| Field          | Type    | Example                    |
|----------------|---------|----------------------------|
| Quality score  | Integer | 9                          |
| Missing fields | List    | estimated_blood_loss       |
| Flags          | List    | non_standard_alignment     |

---

## Tech Stack

| Component        | Technology                    | Reason                          |
|------------------|-------------------------------|---------------------------------|
| Language         | Python 3.11                   | Core build language             |
| LLM local        | Llama 3.1 8B via Ollama       | Free, local, privacy-preserving |
| LLM API          | GPT-4o / Claude Sonnet        | Evaluation comparison           |
| Data validation  | Python dataclasses + Pydantic | Schema enforcement              |
| Dashboard        | Streamlit                     | Fast, clean, demoable           |
| Charts           | Plotly                        | Interactive visualisation       |
| Config           | YAML                          | Clean config and code separation|
| Output format    | JSON                          | Structured, queryable, portable |

---

## Project Structure

    surgical-report-intelligence/
    |
    +-- README.md                        <- This file
    +-- MODEL_CARD.md                    <- Responsible AI documentation
    +-- CASE_STUDY.md                    <- Full project case study
    +-- requirements.txt                 <- Python dependencies
    |
    +-- configs/
    |   +-- config.yaml                  <- Model settings and paths
    |
    +-- prompts/
    |   +-- extraction_prompt.txt        <- Versioned LLM extraction prompt
    |
    +-- data/
    |   +-- raw/                         <- Synthetic operative reports (.txt)
    |   +-- extracted/                   <- LLM extraction output (.json)
    |   +-- evaluation/
    |       +-- ground_truth.json        <- Ground truth labels
    |       +-- evaluation_results.json  <- Full evaluation results
    |       +-- evaluation_report.txt    <- Human-readable summary
    |
    +-- src/
    |   +-- data_generation/
    |   |   +-- report_generator.py      <- Synthetic report generator
    |   +-- extraction/
    |   |   +-- extractor.py             <- LLM extraction pipeline
    |   +-- evaluation/
    |   |   +-- evaluator.py             <- Evaluation framework
    |   +-- dashboard/
    |       +-- app.py                   <- Streamlit dashboard
    |
    +-- docs/
        +-- interview_guide.md           <- Interview preparation

---

## Procedures and Implant Systems

### Procedures Covered

| Procedure                         | Code | Volume UK NHS  |
|-----------------------------------|------|----------------|
| Total Knee Replacement            | TKR  | ~110,000/year  |
| Total Hip Replacement             | THR  | ~80,000/year   |
| Unicompartmental Knee Replacement | UKR  | ~10,000/year   |

### Implant Systems Included

| Manufacturer    | TKR System              | THR System                      | UKR System          |
|-----------------|-------------------------|---------------------------------|---------------------|
| Stryker         | Triathlon, Triathlon TS | Accolade II/Trident, Exeter/Trident | Triathlon PKR   |
| Zimmer Biomet   | Persona, NexGen         | Taperloc/Continuum, CPT/Trilogy | Oxford, Vanguard M  |
| Smith+Nephew    | Journey II, LEGION      | Anthology/R3, Exeter V40/R3     | Journey UNI, LEGION UNI |

### Navigation and Robotics Systems

| System                  | Manufacturer   | Procedures     |
|-------------------------|----------------|----------------|
| Stryker Mako            | Stryker        | TKR, THR, UKR  |
| Zimmer Rosa             | Zimmer Biomet  | TKR, THR       |
| Smith+Nephew NAVIO      | Smith+Nephew   | TKR, UKR       |

---

## Clinical and Ethical Considerations

### No Real Patient Data
All data used in this project is fully synthetic.
No real patient records, operative reports, or clinical data
were used at any stage of development or evaluation.

### Decision Support Only
This system is positioned as audit and quality support tooling,
not autonomous clinical decision-making. All extraction outputs
should be reviewed by a qualified clinician or audit professional
before use in governance processes.

### Human Review Triggers
Extractions with overall confidence below 0.70 are automatically
flagged for human review. High-stakes fields (implant manufacturer,
complications, navigation usage) are specifically monitored for
hallucination risk.

### Hallucination Detection
Hallucination detection is built into the evaluation pipeline.
Fields where the model returns a value not present in the source
report are flagged as HIGH or MEDIUM risk depending on clinical
significance.

### Privacy-Preserving Deployment
The primary model (Llama 3.1 via Ollama) runs entirely locally.
No data leaves the machine. This is the correct default for any
clinical AI prototype and a prerequisite for NHS deployment contexts.

---

## Limitations

| Limitation             | Detail                                                                  |
|------------------------|-------------------------------------------------------------------------|
| Synthetic data         | Real-world performance requires validation on de-identified real reports |
| Dataset size           | 30 reports is sufficient for prototype evaluation, not production       |
| Model size             | Llama 3.1 8B is capable but not state-of-the-art for clinical NLP      |
| No outcome linkage     | Reports are not linked to patient outcomes or registry data             |
| Single procedure only  | Multi-procedure reports not handled                                     |
| Not clinically validated | Not validated against RCS or NICE operative report standards          |
| Regulatory status      | Not assessed for MHRA Software as a Medical Device classification       |

---

## Roadmap

### If Given More Time
- Validate on real de-identified reports with clinical expert review
- Formal model comparison: GPT-4o vs Claude Sonnet vs Llama 3.1
- Feedback capture interface for clinician corrections
- Fine-tuning pipeline using corrected extractions
- Extend to trauma procedures (hip fracture, distal radius ORIF)

### If This Were a Real Product
- Clinical governance framework and information governance review
- MHRA SaMD regulatory assessment
- Pilot with surgical training programme or hospital audit team
- EPR integration (Epic, Cerner)
- Implant registry data feed (NJR compatibility)
- Model monitoring and drift detection in production

---

## Running the Project

### Prerequisites
- Python 3.11+
- Ollama installed and running (https://ollama.com)
- 8GB+ RAM recommended for Llama 3.1

### Setup

    git clone https://github.com/yourusername/surgical-report-intelligence
    cd surgical-report-intelligence
    python -m venv venv
    venv\\Scripts\\activate
    pip install -r requirements.txt
    ollama pull llama3.1

### Run Each Milestone

    python src/data_generation/report_generator.py
    python src/extraction/extractor.py
    python src/evaluation/evaluator.py
    streamlit run src/dashboard/app.py

### Inspect Individual Results

    python -c "from src.extraction.extractor import inspect_extraction; inspect_extraction('TKR-001')"
    python -c "from src.extraction.extractor import compare_with_ground_truth; compare_with_ground_truth('TKR-001')"

---

## Related Documents

| Document        | Purpose                                                                 |
|-----------------|-------------------------------------------------------------------------|
| MODEL_CARD.md   | Responsible AI documentation — intended use, limitations, ethics        |
| CASE_STUDY.md   | Full project case study — problem, decisions, results, learnings        |

---

## Author

Shuqiao Xie, PhD
Medtech founder · Surgical AI researcher · AI Product Leader
London, UK

LinkedIn: https://linkedin.com/in/yourprofile
GitHub:   https://github.com/yourusername

---

## Licence

MIT Licence

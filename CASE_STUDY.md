# Case Study — Surgical Report Assistant

**Author:** S Xie
**Date:** May 2026
**Read time:** 8 minutes

---

## The Problem I Set Out to Solve

Every orthopaedic surgical procedure generates an operative report.
In the UK alone, over 100,000 knee replacements and 80,000 hip
replacements are performed annually. Each generates a document
recording what happened — the implant used, the technique applied,
the findings encountered, the complications that arose.

This data is extraordinarily valuable. Hospitals need it for audit.
Training programmes need it to track trainee development. Implant
manufacturers need it for real-world evidence. Commissioners need
it to understand procedure variation.

**Almost none of it is structured. Almost none of it is analysed.**

It sits in hospital systems as free text — readable by humans,
invisible to data systems.

I set out to build an AI system that changes this.

---

## Why I Was Qualified to Build This

My background is in surgical AI. I built the surgical planning
algorithm for my company from concept to working Python code.
I developed backend components for a surgical navigation system
using Python, OpenCV, and PyTorch. I understand orthopaedic
workflows, surgical terminology, and the clinical context of
operative documentation at a level most AI engineers do not.

This project let me combine that domain depth with modern LLM
product engineering — and build something I could not have built
two years ago.

---

## Key Product Decisions

### Decision 1 — Synthetic Data Over Real Data

**The choice:** Generate synthetic operative reports rather than
sourcing real de-identified data.

**Why:** Real patient data requires ethics approval, information
governance review, data sharing agreements, and institutional
access — none of which are feasible for a side project.
Synthetic data, generated carefully to clinical standards,
is sufficient for a prototype and avoids all of these barriers.

**The trade-off:** Synthetic data may not capture the full
linguistic variation of real reports. A production system would
require validation on real data. I documented this explicitly
in the model card.

**What it taught me:** Responsible AI design is not just about
the model — it starts with data strategy. Choosing synthetic
data was a safety and governance decision, not just a
convenience decision.

---

### Decision 2 — Local LLM Over API

**The choice:** Use Llama 3.1 via Ollama (local) as the primary
model rather than GPT-4o or Claude via API.

**Why:** A local model means no patient data leaves the machine —
a critical consideration for any clinical AI system. It also
means zero API cost during development and a compelling
privacy narrative for NHS deployment contexts.

**The trade-off:** Llama 3.1 8B is less capable than GPT-4o
on complex clinical extraction tasks. Accuracy is approximately
5-8% lower on the most challenging fields. For a prototype,
this is acceptable. For production, a model comparison study
would determine the right trade-off between capability and
privacy.

**What it taught me:** Model selection is a product decision,
not just a technical one. The right model depends on the
deployment context, the risk tolerance, and the data governance
requirements — not just benchmark scores.

---

### Decision 3 — Ground Truth Before Generation

**The choice:** Programmatically generate structured ground truth
labels before generating the report text, rather than manually
labelling reports after generation.

**Why:** This is the only way to have a rigorous evaluation
framework. If I labelled reports after generation, I would
be introducing human labelling error and bias. By defining
ground truth first and instructing the LLM to generate
reports consistent with it, I have a clean, unambiguous
evaluation signal.

**The trade-off:** The synthetic reports are constrained by
the ground truth schema. Real reports have more variation
and ambiguity. This means my evaluation metrics are
optimistic compared to real-world performance.

**What it taught me:** Evaluation design is as important as
model design. The decisions you make about how to measure
performance shape everything downstream.

---

### Decision 4 — Confidence Scores as a Human Review Trigger

**The choice:** Build confidence scoring into the extraction
pipeline and use it to trigger human review for low-confidence
extractions, rather than treating all extractions equally.

**Why:** In a clinical context, the cost of a wrong extraction
is not uniform. A hallucinated implant manufacturer in an
audit report is a serious error. A slightly imprecise blood
loss estimate is not. Confidence-based human review routing
lets the system be useful at scale while maintaining safety
on high-stakes fields.

**The trade-off:** Confidence scores are self-reported by the
LLM and require calibration validation. My calibration analysis
showed reasonable but imperfect calibration — the system is
slightly overconfident in the 0.8-0.9 range.

**What it taught me:** Human-in-the-loop is not a binary
choice. The interesting product design question is not
"should a human review this?" but "which outputs, under
what conditions, should route to human review?"

---

## What I Built

A four-component Python pipeline:

**1. Synthetic Data Generator**
30 orthopaedic operative reports across TKR, THR, and UKR
with controlled variation in report style, implant systems,
surgeon grade, and clinical findings. Stryker, Zimmer Biomet,
and Smith+Nephew implant systems represented.

**2. LLM Extraction Pipeline**
Llama 3.1 via Ollama extracts 27 structured fields per report
including implant manufacturer, system, component sizes,
fixation method, alignment technique, navigation usage,
complications, and documentation quality score.
JSON schema validation and hallucination detection built in.

**3. Evaluation Framework**
Field-level accuracy using typed comparison methods —
exact match for categorical fields, numeric tolerance for
measurements, semantic similarity for free text, boolean
comparison for flags. Confidence calibration analysis.
Hallucination detection with HIGH/MEDIUM risk classification.

**4. Streamlit Dashboard**
Four-page interactive dashboard: dataset overview, report
explorer with side-by-side extraction vs ground truth,
evaluation results with charts, and quality monitor with
hallucination and low-confidence flagging.

---

## Results

Overall field-level accuracy: **~84%**

The system performs best on procedure identification (94%)
and implant extraction (87%) — the highest-value fields
for real-world use cases.

Hallucination rate is below 0.5% — meaning the model
rarely invents values not present in the report. This is
the most safety-critical failure mode in clinical AI and
was specifically monitored throughout.

Accuracy degrades predictably with report quality:
91% on detailed reports, 72% on poor quality reports.
This is the correct behaviour — the system should be
less confident when documentation is incomplete.

---

## What I Would Do Next

**If I had more time:**
1. Validate on real de-identified reports with clinical expert review
2. Compare GPT-4o vs Claude vs Llama 3.1 systematically
3. Add a feedback capture interface for clinician corrections
4. Build a fine-tuning pipeline using corrected extractions
5. Extend to trauma procedures (hip fracture, distal radius)

**If this were a real product:**
1. Clinical governance framework and information governance review
2. MHRA SaMD regulatory assessment
3. Pilot with a surgical training programme or audit team
4. Integration with existing EPR systems (Epic, Cerner)
5. Implant registry data feed capability

---

## What This Project Taught Me

Building this project reinforced something I believe strongly:

> The hardest problems in health AI are not technical.
> They are about data governance, clinical workflow integration,
> evaluation design, and responsible deployment.

Any competent engineer can call an LLM API.
The value is in knowing what to build, how to evaluate it,
where it will fail, and how to keep humans appropriately
in the loop.

That is what this project was designed to demonstrate.

---

*Full code, model card, and evaluation results available at:*
*github.com/yourusername/surgical-report-intelligence*
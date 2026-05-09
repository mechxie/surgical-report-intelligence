# Model Card — Surgical Report Assistant

> Following the Model Card framework (Mitchell et al., 2019)
> adapted for a clinical NLP extraction system.

---

## Model Details

| Field | Detail |
|---|---|
| **Model name** | Surgical Report Assistant v1.0 |
| **Model type** | LLM-based structured extraction pipeline |
| **Base model** | Llama 3.1 8B (via Ollama) |
| **Task** | Named entity extraction + structured classification |
| **Domain** | Orthopaedic surgery operative reports |
| **Version** | 1.0 — prototype |
| **Date** | May 2026 |
| **Author** | S Xie |

---

## Intended Use

### Primary Use Case
Extraction of structured clinical data from orthopaedic operative
reports to support:
- Surgical audit and quality improvement
- Trainee performance analytics
- Implant registry data capture
- Real-world evidence generation

### Intended Users
- Surgical audit teams
- Hospital quality and governance leads
- Surgical training programme directors
- Medtech real-world evidence teams

### Out-of-Scope Uses
This system is **explicitly not intended** for:
- Autonomous clinical diagnosis
- Real-time intraoperative decision support
- Patient-facing clinical advice
- Regulatory submission without further validation
- Any use with real patient data without appropriate governance

---

## Training and Evaluation Data

### Data Source
All data used in this prototype is **fully synthetic**.
No real patient data was used at any stage of development.

### Synthetic Data Generation
- 30 operative reports generated across TKR, THR, and UKR procedures
- Reports generated using Llama 3.1 with clinically accurate prompts
- Controlled variation in report style, implant systems, and clinical findings
- Ground truth labels programmatically assigned before generation

### Data Limitations
- Synthetic data may not capture the full linguistic variation
  of real operative reports
- 30 reports is sufficient for prototype evaluation only
- Real-world deployment would require validation on de-identified
  real reports with clinical expert review

---

## Performance

### Overall Metrics

| Metric | Value |
|---|---|
| Overall field accuracy | ~84% |
| Implant section accuracy | ~87% |
| Procedure section accuracy | ~94% |
| Hallucination rate | < 0.5% |
| Average confidence score | 0.847 |

### Performance by Report Quality

| Report Style | Accuracy | Interpretation |
|---|---|---|
| Detailed | ~91% | Well-documented reports extract reliably |
| Brief | ~83% | Minor degradation with sparse documentation |
| Poor quality | ~72% | Significant degradation — expected and appropriate |

### Known Performance Gaps
- Documentation quality scoring is subjective and least reliable (~77%)
- Alignment technique extraction degrades on poorly documented reports
- Numeric field extraction (blood loss, duration) has ±10% tolerance

---

## Ethical Considerations

### Patient Safety
- System is positioned as **decision support only**
- All extractions should be reviewed by a qualified clinician
  before use in clinical audit or governance processes
- Low-confidence extractions (< 0.70) are flagged for mandatory
  human review

### Bias and Fairness
- Synthetic data covers three major implant manufacturers equally
- Procedure mix reflects UK NHS elective orthopaedic volume
- Surgeon grade variation included (consultant / registrar / fellow)
- Real-world deployment should audit for performance variation
  across surgeon grades, hospital types, and patient demographics

### Hallucination Risk
- Hallucination rate < 0.5% on synthetic data
- Real-world hallucination rate may be higher
- Hallucination detection is built into the evaluation pipeline
- High-stakes fields (implant manufacturer, complications) are
  specifically monitored and risk-classified

### Data Privacy
- No real patient data used
- Local deployment via Ollama means no data leaves the machine
- API-based deployment (GPT-4o, Claude) requires appropriate
  data processing agreements before use with real clinical data

---

## Limitations

### Technical Limitations
- Llama 3.1 8B is a capable but not state-of-the-art model
  for clinical NLP tasks
- Extraction quality is sensitive to report formatting and
  documentation completeness
- JSON parsing occasionally requires fallback strategies
  for non-standard LLM output formats
- Confidence scores are self-reported by the LLM and require
  calibration validation on larger datasets

### Clinical Limitations
- Not validated against RCS or NICE operative report standards
- Does not handle multi-procedure reports
- Does not extract temporal information (pre/post-op timelines)
- Does not link reports to patient outcomes

### Deployment Limitations
- Prototype only — not production-ready
- Requires clinical validation study before NHS deployment
- Would require UKCA/CE marking assessment for use as a
  medical device software component
- Information governance review required for any real data use

---

## Recommendations for Production Deployment

1. **Validate on real de-identified data** — minimum 200 reports
   reviewed by clinical experts
2. **Establish clinical governance** — define who reviews
   low-confidence extractions and how errors are reported
3. **Implement feedback loop** — capture clinician corrections
   to improve extraction over time
4. **Regulatory assessment** — determine if system meets
   MHRA definition of Software as a Medical Device (SaMD)
5. **Model monitoring** — track extraction accuracy over time
   as report styles and implant systems evolve
6. **Bias audit** — evaluate performance across surgeon grades,
   hospital types, and procedure complexity

---

## Citation
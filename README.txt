# Hospital Readmission & Patient Feedback Triage — Starter Dataset

IMPORTANT: Every row in these files is SYNTHETIC and generated for an academic prototype.
These are not real patient records, are not clinically validated, and must not be used for diagnosis, treatment, or real hospital decisions.

## Files
- patients.csv: 1,000 synthetic patient admission records. `readmitted_30d` is a binary target (1=yes, 0=no) generated from a simple illustrative risk formula.
- lab_results.json: 1,000 synthetic lab-record objects keyed by patient_id.
- patient_feedback.csv: 1,500 synthetic feedback records with example complaint categories and illustrative sentiment labels.

## Suggested use
1. Load patients.csv and inspect missing values and duplicates.
2. Preprocess features; split train/test before fitting transformations.
3. Use `readmitted_30d` as a teaching target only. Report class balance and use recall, precision, F1, ROC-AUC and confusion matrix.
4. Analyse `feedback_text` using NLP and compare model output to `sentiment_demo_label` only as an illustrative label.
5. Join lab_results.json and patients.csv using patient_id where useful.

## Limitations
The data is synthetic and intentionally simplified. Its distributions and labels do not represent any real hospital population. Do not claim clinical accuracy or generalizability.

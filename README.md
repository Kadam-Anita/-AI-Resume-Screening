# AI Resume Screening System

A Streamlit dashboard that screens student resumes against a job description. It extracts candidate details, compares skills, runs the trained `best_model.pkl` pipeline, and shows match scores and improvement suggestions.

Outputs are screening recommendations to support human review, not hiring decisions.

## Features

- Upload resumes (PDF or DOCX) and job descriptions (pasted text or PDF/DOCX)
- Extract name, education, experience, skills, projects and certifications
- Identify matched skills, missing skills and experience gaps
- Semantic similarity with Sentence-Transformers (TF-IDF fallback)
- Hiring prediction and probability from `best_model.pkl`
- Match score, improvement suggestions and Plotly charts
- Graceful handling of missing fields and invalid files

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Place `best_model.pkl` in the same folder as `app.py`.

## Run

```bash
streamlit run app.py
```

## Notes

- The model's 7 input features are unchanged: `experience_years`, `salary_expectation`, `projects_count`, `education`, `job_role`, `skills`, `certifications`.
- `salary_expectation` is entered in the sidebar because resumes don't include it.
- The first run downloads the sentence-transformer model (about 90 MB).
- Scanned PDFs without a text layer are not supported (no OCR).
- Maximum file size is 5 MB per upload.

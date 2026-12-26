"""
AI Resume Screening System
Screening recommendations only. These are decision-support outputs, not hiring decisions.
"""
from __future__ import annotations

import html
import io
import re
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import sklearn.compose._column_transformer as _ct
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity

# Compatibility shim: the pickled model was saved with scikit-learn 1.6.x.
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best_model.pkl"
MAX_FILE_MB = 5
CURRENT_YEAR = date.today().year
AUTO_ROLE = "Auto-detect from job description"

# The 7 features the trained pipeline expects. Do not change names or order.
FEATURES = [
    "experience_years", "salary_expectation", "projects_count",
    "education", "job_role", "skills", "certifications",
]
JOB_ROLES = ["AI Researcher", "Cybersecurity Analyst", "Data Scientist", "Software Engineer"]

SKILL_BANK = {
    "Python": [], "SQL": [], "Java": [], "C++": [], "C#": [], "JavaScript": [], "TypeScript": [],
    "React": [], "Node.js": ["nodejs", "node js"], "Django": [], "Flask": [], "FastAPI": [],
    "HTML": [], "CSS": [], "Linux": [], "Git": [], "Docker": [], "Kubernetes": ["k8s"],
    "AWS": [], "Azure": [], "GCP": ["google cloud"], "Terraform": [], "Spark": ["pyspark"],
    "Hadoop": [], "Kafka": [], "Airflow": [], "Databricks": [], "Pandas": [], "NumPy": [],
    "Scikit-learn": ["sklearn", "scikit learn"], "TensorFlow": [], "PyTorch": [], "Keras": [],
    "Machine Learning": ["ml"], "Deep Learning": [], "NLP": ["natural language processing"],
    "Computer Vision": [], "LLM": ["large language model"], "Generative AI": ["genai", "gen ai"],
    "MLOps": [], "MLflow": [], "Statistics": [], "Data Analysis": [], "Data Visualization": [],
    "Tableau": [], "Power BI": ["powerbi"], "Excel": [], "Networking": [], "Cybersecurity": [],
    "Ethical Hacking": [], "Penetration Testing": ["pentest", "pen testing"],
    "Cloud Computing": [], "REST API": ["rest apis", "restful"], "Microservices": [],
    "CI/CD": ["ci cd"], "Jenkins": [], "MongoDB": [], "PostgreSQL": ["postgres"], "MySQL": [],
    "Redis": [], "Hugging Face": ["huggingface"], "LangChain": [], "Matplotlib": [],
    "Plotly": [], "Streamlit": [], "Communication": [], "Teamwork": [],
}

EDU_PATTERNS = {
    "PhD": r"\b(?:ph\.?\s?d|doctorate|doctor of philosophy)\b",
    "MBA": r"\bmba\b|master of business",
    "M.Tech": r"\b(?:m\.\s?tech|mtech|m\.\s?e\b|m\.\s?sc\b|msc\b|master(?:'?s)?\b)",
    "B.Tech": r"\b(?:b\.\s?tech|btech|b\.\s?e\b|bachelor of (?:technology|engineering))",
    "B.Sc": r"\b(?:b\.\s?sc|bsc|bachelor(?:'?s)?\b)",
}
EDU_PRIORITY = ["PhD", "MBA", "M.Tech", "B.Tech", "B.Sc"]
EDU_LINE = re.compile(
    r"\b(university|college|institute|school|degree|bachelor|master|diploma|b\.?\s?tech|m\.?\s?tech|b\.?\s?sc|mba|ph\.?\s?d)\b",
    re.I,
)
BULLET = re.compile(r"^\s*(?:[•\-\*▪●]|\d+[.)])\s+")
QUALIFIER = r"(?:(?:academic|technical|personal|key|relevant|major|professional|work|core|selected|notable)\s+)?"
SECTION_HEADERS = {
    "projects": QUALIFIER + r"projects?",
    "certifications": QUALIFIER + r"(?:certifications?|certificates?|licen[sc]es?)",
    "experience": QUALIFIER + r"(?:experience|work experience|employment(?: history)?|internships?)",
    "education": QUALIFIER + r"(?:education|academics?)",
    "skills": QUALIFIER + r"(?:skills?|skill set|technical skills|core competencies|tech stack)",
}
REQ_PATTERN = re.compile(
    r"\b(required|requirements?|must|essential|mandatory|need to|should have|proficien\w*|experience (?:with|in)|qualifications?)\b",
    re.I,
)
QUAL_PATTERN = re.compile(r"\b(degree|bachelor|master|ph\.?d|b\.?tech|m\.?tech|b\.?sc|mba|certif\w*|diploma)\b", re.I)
ROLE_RULES = [
    ("Data Scientist", r"data scien"),
    ("AI Researcher", r"machine learning|\bml\b|\bai\b|deep learning|\bnlp\b|\bllm\b|generative ai|mlops|computer vision|research"),
    ("Cybersecurity Analyst", r"cyber|security analyst|\bsoc\b|penetration|pentest|threat|siem|vulnerab"),
]


def _compile_skill(skill: str, aliases: list[str]) -> re.Pattern:
    terms = sorted({skill, *aliases}, key=len, reverse=True)
    pattern = r"(?<![\w+#.])(?:" + "|".join(re.escape(t) for t in terms) + r")(?![\w+#])"
    return re.compile(pattern, re.IGNORECASE)


SKILL_PATTERNS = {s: _compile_skill(s, a) for s, a in SKILL_BANK.items()}


# ----------------------------------------------------------------------------
# Data classes
# ----------------------------------------------------------------------------
@dataclass
class ParsedResume:
    file_name: str
    name: str | None
    email: str | None
    phone: str | None
    education_level: str | None
    education_lines: list[str]
    experience_years: float | None
    projects: list[str]
    certifications: list[str]
    skills: list[str]
    text: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class JobDescription:
    text: str
    title_guess: str
    role_guess: str
    required_skills: list[str]
    all_skills: list[str]
    required_years: float | None
    qualifications: list[str]
    keywords: list[str]
    warnings: list[str] = field(default_factory=list)


@dataclass
class ScreeningResult:
    resume: ParsedResume
    job_role: str
    model_label: int | None
    model_prob: float | None
    model_error: str | None
    semantic: float
    sem_method: str
    matched: list[str]
    missing: list[str]
    skill_coverage: float | None
    exp_gap: float
    exp_coverage: float
    match_pct: float
    recommendation: str
    tone: str
    suggestions: list[str]
    model_input: pd.DataFrame
    notes: list[str]
    warnings: list[str]


# ----------------------------------------------------------------------------
# Model and NLP resources (cached)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading ML model...")
def load_model():
    if not MODEL_PATH.exists():
        return None, f"Model file not found: {MODEL_PATH.name}"
    try:
        model = joblib.load(MODEL_PATH)
        # Restore an attribute that newer scikit-learn expects on pickled imputers.
        for _, trans, _ in model.named_steps["preprocessor"].transformers_:
            for step in getattr(trans, "named_steps", {}).values():
                if isinstance(step, SimpleImputer) and not hasattr(step, "_fill_dtype"):
                    step._fill_dtype = step.statistics_.dtype
        return model, None
    except Exception as exc:
        return None, f"Could not load model: {exc}"


@st.cache_resource(show_spinner=False)
def load_spacy():
    try:
        import spacy
        return spacy.load("en_core_web_sm")
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading sentence-transformer (first run only)...")
def load_sentence_model():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        return None


# ----------------------------------------------------------------------------
# File reading and validation
# ----------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = text.replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def read_uploaded_file(uploaded) -> tuple[str, str | None]:
    """Return (text, error). Never raises."""
    data = uploaded.getvalue()
    name = uploaded.name.lower()
    if not data:
        return "", "File is empty."
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        return "", f"File is larger than {MAX_FILE_MB} MB."
    try:
        if name.endswith(".pdf"):
            if not data[:5].startswith(b"%PDF"):
                return "", "File is not a valid PDF."
            import fitz  # PyMuPDF
            with fitz.open(stream=data, filetype="pdf") as doc:
                if doc.needs_pass:
                    return "", "Password-protected PDFs are not supported."
                text = "\n".join(page.get_text() for page in doc)
        elif name.endswith(".docx"):
            if not zipfile.is_zipfile(io.BytesIO(data)):
                return "", "File is not a valid DOCX."
            import docx  # python-docx
            document = docx.Document(io.BytesIO(data))
            parts = [p.text for p in document.paragraphs]
            for table in document.tables:
                for row in table.rows:
                    parts.append(" | ".join(c.text for c in row.cells))
            text = "\n".join(parts)
        else:
            return "", "Unsupported file type. Upload a PDF or DOCX."
    except Exception as exc:
        return "", f"Could not read this file ({type(exc).__name__})."

    text = clean_text(text)
    if len(text) < 40:
        return "", "Little or no text found. Scanned images need OCR first."
    return text, None


# ----------------------------------------------------------------------------
# Resume parsing
# ----------------------------------------------------------------------------
def split_sections(text: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for line in text.splitlines():
        stripped = line.strip()
        key = None
        if stripped and len(stripped.split()) <= 4 and not BULLET.match(stripped):
            low = re.sub(r"[:\-–|]+$", "", stripped).strip().lower()
            for name, pattern in SECTION_HEADERS.items():
                if re.fullmatch(pattern, low, re.I):
                    key = name
                    break
        if key:
            current = key
            sections.setdefault(key, [])
        else:
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def extract_name(text: str) -> str | None:
    for line in text.splitlines()[:6]:
        s = line.strip()
        if (
            2 <= len(s.split()) <= 4
            and re.fullmatch(r"[A-Za-z][A-Za-z .'-]{2,50}", s)
            and not re.search(r"resume|curriculum|\bcv\b|engineer|developer|student|profile", s, re.I)
        ):
            return s.title() if s.isupper() else s
    return None


def detect_education(text: str) -> str | None:
    for level in EDU_PRIORITY:
        if re.search(EDU_PATTERNS[level], text, re.I):
            return level
    return None


def _years_in(text: str) -> list[float]:
    values = [float(v) for v in re.findall(r"(\d{1,2}(?:\.\d)?)\+?\s*(?:years?|yrs?)\b", text, re.I)]
    return [v for v in values if v <= 40]


def estimate_experience(text: str) -> float | None:
    explicit = _years_in(text)
    if explicit:
        return max(explicit)
    total = 0
    for line in text.splitlines():
        if EDU_LINE.search(line):
            continue
        for start, end in re.findall(
            r"\b((?:19|20)\d{2})\s*(?:-|–|to)\s*((?:19|20)\d{2}|present|current)\b", line, re.I
        ):
            end_year = CURRENT_YEAR if not end.isdigit() else int(end)
            total += max(0, end_year - int(start))
    return float(min(total, 40)) if total else None


def extract_projects(section: str) -> list[str]:
    lines = [l.strip() for l in section.splitlines() if l.strip()]
    if not lines:
        return []
    bullets = [BULLET.sub("", l)[:120] for l in lines if BULLET.match(l)]
    if bullets:
        return bullets
    return [l[:120] for l in lines if len(l) <= 80 and not l.endswith(".")][:10]


def extract_certifications(text: str, section: str) -> list[str]:
    lines = [l.strip(" •-*▪●\t") for l in section.splitlines() if len(l.strip()) > 3]
    if not lines:
        lines = [l.strip(" •-*▪●\t") for l in text.splitlines() if re.search(r"certif|credential", l, re.I)]
    return [l[:150] for l in lines][:10]


def extract_skills(text: str) -> list[str]:
    return [skill for skill, pattern in SKILL_PATTERNS.items() if pattern.search(text)]


def parse_resume(file_name: str, text: str) -> ParsedResume:
    sections = split_sections(text)
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    phone = re.search(r"(?<!\d)(\+?\d[\d\s\-()]{8,}\d)(?!\d)", text)
    education_lines = [l.strip() for l in text.splitlines() if EDU_LINE.search(l)][:6]
    parsed = ParsedResume(
        file_name=file_name,
        name=extract_name(text),
        email=email.group(0) if email else None,
        phone=phone.group(1).strip() if phone else None,
        education_level=detect_education(text),
        education_lines=education_lines,
        experience_years=estimate_experience(text),
        projects=extract_projects(sections.get("projects", "")),
        certifications=extract_certifications(text, sections.get("certifications", "")),
        skills=extract_skills(text),
        text=text,
    )
    if not parsed.name:
        parsed.warnings.append("Name could not be identified.")
    if not parsed.email:
        parsed.warnings.append("No email address found.")
    if not parsed.education_level:
        parsed.warnings.append("Education level not detected.")
    if parsed.experience_years is None:
        parsed.warnings.append("Experience duration not found; 0 years is used for the model.")
    if not parsed.projects:
        parsed.warnings.append("No projects found.")
    elif not any(BULLET.match(l) for l in sections.get("projects", "").splitlines()):
        parsed.warnings.append("Project count is estimated from short lines.")
    if not parsed.certifications:
        parsed.warnings.append("No certifications found.")
    if not parsed.skills:
        parsed.warnings.append("No recognised skills found in the resume.")
    return parsed


# ----------------------------------------------------------------------------
# Job description parsing (spaCy when available, rules otherwise)
# ----------------------------------------------------------------------------
def split_sentences(text: str, nlp) -> list[str]:
    lines = [l.strip().lstrip("•-*▪●· \t") for l in text.splitlines() if l.strip()]
    if nlp is None:
        return [s.strip() for line in lines for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    out: list[str] = []
    for doc in nlp.pipe(lines[:400]):
        out.extend(s.text.strip() for s in doc.sents if s.text.strip())
    return out


def infer_job_role(text: str) -> str:
    for role, pattern in ROLE_RULES:
        if re.search(pattern, text, re.I):
            return role
    return "Software Engineer"


def _keywords(nlp, req_text: str, exclude: set[str]) -> list[str]:
    if nlp is None or not req_text:
        return []
    counts: Counter = Counter()
    for chunk in nlp(req_text[:20000]).noun_chunks:
        tokens = [t for t in chunk if t.is_alpha and not t.is_stop]
        if not tokens or len(chunk) > 4:
            continue
        phrase = " ".join(t.lower_ for t in tokens)
        if len(phrase) >= 3 and phrase not in exclude:
            counts[phrase] += 1
    return [p for p, _ in counts.most_common(10)]


def parse_job_description(text: str) -> JobDescription:
    nlp = load_spacy()
    warnings: list[str] = []
    sentences = split_sentences(text, nlp)

    req_text = " ".join(s for s in sentences if REQ_PATTERN.search(s))
    all_skills = extract_skills(text)
    req_skills = extract_skills(req_text)
    required = req_skills or all_skills
    if not req_skills and all_skills:
        warnings.append("No explicitly required skills found; all detected skills are treated as required.")
    if not all_skills:
        warnings.append("No known skills were detected in the job description.")

    years = _years_in(" ".join(s for s in sentences if re.search(r"experience|years", s, re.I)))
    if not years:
        warnings.append("No required years of experience found.")
    if nlp is None:
        warnings.append("spaCy model not installed; using simple rules for sentences and keywords.")

    title = next((l.strip() for l in text.splitlines() if l.strip()), "Untitled role")[:80]
    return JobDescription(
        text=text,
        title_guess=title,
        role_guess=infer_job_role(text),
        required_skills=required,
        all_skills=all_skills,
        required_years=max(years) if years else None,
        qualifications=[s.strip(" -•*\t") for s in sentences if QUAL_PATTERN.search(s)][:6],
        keywords=_keywords(nlp, req_text, {s.lower() for s in all_skills}),
        warnings=warnings,
    )


# ----------------------------------------------------------------------------
# Similarity
# ----------------------------------------------------------------------------
def semantic_similarity(resume_text: str, jd_text: str) -> tuple[float, str]:
    model = load_sentence_model()
    if model is not None:
        emb = model.encode([resume_text[:5000], jd_text[:5000]], normalize_embeddings=True)
        return float(np.clip(float(emb[0] @ emb[1]), 0.0, 1.0)), "Sentence-Transformers (all-MiniLM-L6-v2)"
    try:
        vec = TfidfVectorizer(stop_words="english").fit_transform([resume_text, jd_text])
        score = float(cosine_similarity(vec[0], vec[1])[0][0])
    except ValueError:
        score = 0.0
    return score, "TF-IDF fallback (install sentence-transformers for semantic scoring)"


# ----------------------------------------------------------------------------
# Model integration
# ----------------------------------------------------------------------------
def build_model_input(resume: ParsedResume, salary: float, job_role: str) -> tuple[pd.DataFrame, list[str]]:
    notes = ["Salary expectation is entered by the reviewer; it is not read from the resume."]
    education = resume.education_level
    if education is None:
        education = "B.Sc"
        notes.append("Education not detected: B.Sc used for the model.")
    experience = resume.experience_years
    if experience is None:
        experience = 0.0
        notes.append("Experience not found: 0 years used for the model.")
    row = pd.DataFrame([{
        "experience_years": float(experience),
        "salary_expectation": float(salary),
        "projects_count": float(len(resume.projects)),
        "education": education,
        "job_role": job_role,
        "skills": ", ".join(resume.skills),
        "certifications": ", ".join(resume.certifications),
    }])[FEATURES]
    return row, notes


def predict_hire(model, row: pd.DataFrame):
    if model is None:
        return None, None, "Model not loaded."
    try:
        proba = model.predict_proba(row)[0]
        classes = list(model.classes_)
        idx = classes.index(1) if 1 in classes else len(classes) - 1
        return int(model.predict(row)[0]), float(proba[idx]), None
    except Exception as exc:
        return None, None, f"Model prediction failed: {exc}"


# ----------------------------------------------------------------------------
# Scoring and recommendations
# ----------------------------------------------------------------------------
def recommendation(match: float, prob: float | None) -> tuple[str, str]:
    model_ok = prob is None or prob >= 0.6
    if match >= 70 and model_ok:
        return "Strong match: suitable for shortlisting after human review", "success"
    if match >= 50 or (prob is not None and prob >= 0.5):
        return "Partial match: review the gaps before deciding", "warning"
    return "Weak match: consider only if other factors justify it", "error"


def build_suggestions(resume: ParsedResume, job: JobDescription, missing: list[str], exp_gap: float) -> list[str]:
    tips = [f"Show evidence of {s}: a project, course or certification that uses it." for s in missing[:5]]
    if exp_gap > 0 and job.required_years:
        tips.append(
            f"The role asks for about {job.required_years:g} years of experience. Highlight internships, "
            "freelance or project work that shows related time."
        )
    if not resume.projects:
        tips.append("Add a Projects section with 2–3 projects, each listing tools used and a measurable outcome.")
    if not resume.certifications and any(re.search(r"certif", q, re.I) for q in job.qualifications):
        tips.append("The job mentions certifications. List any relevant ones you hold or are pursuing.")
    if not resume.email:
        tips.append("Add a professional email address to the header.")
    if not resume.education_level:
        tips.append("State your degree and university explicitly in an Education section.")
    if not resume.name:
        tips.append("Put your full name at the top of the resume.")
    if not tips:
        tips.append("The resume covers the main requirements. Mirror the job description's exact wording in the summary.")
    return tips


def analyze(resume, job, model, salary, job_role, semantic, sem_method) -> ScreeningResult:
    candidate_skills = {s.lower() for s in resume.skills}
    matched = [s for s in job.required_skills if s.lower() in candidate_skills]
    missing = [s for s in job.required_skills if s.lower() not in candidate_skills]
    skill_cov = len(matched) / len(job.required_skills) if job.required_skills else None

    cand_years = resume.experience_years or 0.0
    if job.required_years:
        exp_cov = min(1.0, cand_years / job.required_years)
        exp_gap = max(0.0, job.required_years - cand_years)
    else:
        exp_cov, exp_gap = 1.0, 0.0

    scores = {"semantic": semantic, "experience": exp_cov}
    weights = {"semantic": 0.5, "experience": 0.1}
    if skill_cov is not None:
        scores["skills"] = skill_cov
        weights["skills"] = 0.4
    match = 100 * sum(weights[k] * scores[k] for k in scores) / sum(weights.values())

    model_input, notes = build_model_input(resume, salary, job_role)
    label, prob, model_error = predict_hire(model, model_input)
    rec, tone = recommendation(match, prob)

    warnings = list(resume.warnings)
    if not job.required_skills:
        warnings.append("No skills in the job description, so skill coverage was not scored.")
    if model_error:
        warnings.append(model_error)

    return ScreeningResult(
        resume=resume, job_role=job_role, model_label=label, model_prob=prob, model_error=model_error,
        semantic=semantic, sem_method=sem_method, matched=matched, missing=missing,
        skill_coverage=skill_cov, exp_gap=exp_gap, exp_coverage=exp_cov, match_pct=match,
        recommendation=rec, tone=tone, suggestions=build_suggestions(resume, job, missing, exp_gap),
        model_input=model_input, notes=notes, warnings=warnings,
    )


# ----------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------
CSS = """
<style>
.hero {background: linear-gradient(135deg,#4f46e5,#0ea5e9); padding:1.6rem 2rem; border-radius:18px;
       color:white; margin-bottom:1.2rem; box-shadow:0 10px 30px rgba(79,70,229,.25);}
.hero h1 {margin:0; font-size:2rem;}
.hero p {margin:.3rem 0 0 0; opacity:.92;}
.pill {display:inline-block; padding:.2rem .65rem; border-radius:999px; font-size:.8rem; margin:.15rem;
       background:rgba(99,102,241,.15); color:#4338ca;}
.pill.hit {background:rgba(16,185,129,.18); color:#047857;}
.pill.miss {background:rgba(239,68,68,.16); color:#b91c1c;}
.muted {color:#6b7280; font-size:.9rem;}
.disclaimer {font-size:.85rem; color:#6b7280; border-left:3px solid #6366f1; padding-left:.7rem; margin-top:1rem;}
</style>
"""


def pills(items: list[str], kind: str = "") -> str:
    if not items:
        return "<span class='muted'>None</span>"
    return "".join(f"<span class='pill {kind}'>{html.escape(i)}</span>" for i in items)


def gauge(value: float, title: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, title={"text": title}, number={"suffix": "%"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#6366f1"},
            "steps": [
                {"range": [0, 50], "color": "rgba(239,68,68,.25)"},
                {"range": [50, 70], "color": "rgba(234,179,8,.25)"},
                {"range": [70, 100], "color": "rgba(16,185,129,.25)"},
            ],
        },
    ))
    fig.update_layout(height=240, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def skill_chart(matched: list[str], missing: list[str]) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=[1] * len(matched), y=matched, orientation="h", name="Matched", marker_color="#10b981")
    fig.add_bar(x=[1] * len(missing), y=missing, orientation="h", name="Missing", marker_color="#ef4444")
    fig.update_layout(
        barmode="stack", height=max(220, 34 * (len(matched) + len(missing)) + 60),
        xaxis=dict(visible=False), margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def display_name(r: ScreeningResult) -> str:
    return r.resume.name or r.resume.file_name


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="AI Resume Screening", page_icon="🎯", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><h1>🎯 AI Resume Screening</h1>'
        "<p>Upload resumes, add a job description, and get skill-gap analysis, similarity scores "
        "and screening recommendations.</p></div>",
        unsafe_allow_html=True,
    )

    model, model_error = load_model()
    if model_error:
        st.warning(f"{model_error}. Match scoring still works; model predictions are disabled.")

    # Sidebar
    st.sidebar.header("⚙️ Settings")
    salary = st.sidebar.number_input(
        "Salary expectation (annual)", min_value=0, max_value=5_000_000, value=80_000, step=1_000,
        help="Not stored in resumes. Used as a model feature.",
    )
    role_choice = st.sidebar.selectbox(
        "Model job-role category", [AUTO_ROLE] + JOB_ROLES,
        help="The trained model only knows these four role categories.",
    )
    st.sidebar.markdown("**System status**")
    st.sidebar.write("ML model:", "✅ loaded" if model else "❌ unavailable")
    st.sidebar.write("spaCy NLP:", "✅ loaded" if load_spacy() else "⚠️ rules only")
    st.sidebar.caption("Predictions are screening recommendations, not hiring decisions.")

    # Inputs side by side
    col_jd, col_res = st.columns(2, gap="large")
    jd_text = ""
    with col_jd:
        st.subheader("1 · Job description")
        mode = st.radio("Input method", ["Paste text", "Upload PDF/DOCX"], horizontal=True,
                        label_visibility="collapsed")
        if mode == "Paste text":
            jd_text = st.text_area("Job description", height=260,
                                   placeholder="Paste the job description here...")
        else:
            jd_file = st.file_uploader("Job description file", type=["pdf", "docx"], key="jd_file")
            if jd_file:
                jd_text, jd_err = read_uploaded_file(jd_file)
                if jd_err:
                    st.error(jd_err)
    with col_res:
        st.subheader("2 · Student resumes")
        resume_files = st.file_uploader("Upload one or more resumes", type=["pdf", "docx"],
                                        accept_multiple_files=True, key="resumes")
        st.caption(f"PDF or DOCX · up to {MAX_FILE_MB} MB each")

    run = st.button("🚀 Run screening", type="primary")

    if run:
        if not jd_text.strip():
            st.error("Provide a job description (pasted text or a readable file).")
        elif not resume_files:
            st.error("Upload at least one resume.")
        else:
            job = parse_job_description(jd_text)
            job_role = job.role_guess if role_choice == AUTO_ROLE else role_choice
            results: list[ScreeningResult] = []
            errors: list[str] = []
            bar = st.progress(0.0, text="Screening resumes...")
            for i, f in enumerate(resume_files, start=1):
                text, err = read_uploaded_file(f)
                if err:
                    errors.append(f"{f.name}: {err}")
                else:
                    resume = parse_resume(f.name, text)
                    sem, method = semantic_similarity(text, job.text)
                    results.append(analyze(resume, job, model, salary, job_role, sem, method))
                bar.progress(i / len(resume_files), text=f"Screened {i}/{len(resume_files)}")
            bar.empty()
            results.sort(key=lambda r: r.match_pct, reverse=True)
            st.session_state.update(results=results, job=job, errors=errors, job_role=job_role)

    results = st.session_state.get("results")
    if results is None:
        st.info("Add a job description and resumes, then click **Run screening**.")
        return

    for e in st.session_state.get("errors", []):
        st.warning(f"Skipped {e}")
    if not results:
        st.error("No resumes could be processed. Check the file types and contents.")
        return

    job: JobDescription = st.session_state["job"]
    avg = sum(r.match_pct for r in results) / len(results)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Resumes screened", len(results))
    c2.metric("Average match", f"{avg:.0f}%")
    c3.metric("Strong matches", sum(r.tone == "success" for r in results))
    c4.metric("Model job role", st.session_state["job_role"])

    tab_over, tab_detail, tab_job = st.tabs(["📊 Overview", "🧑‍🎓 Candidate detail", "📝 Job analysis"])

    # Overview
    with tab_over:
        df = pd.DataFrame([{
            "Candidate": display_name(r),
            "File": r.resume.file_name,
            "Match %": round(r.match_pct, 1),
            "Model probability %": round(r.model_prob * 100, 1) if r.model_prob is not None else None,
            "Matched skills": len(r.matched),
            "Missing skills": len(r.missing),
            "Experience (yrs)": r.resume.experience_years,
            "Recommendation": r.recommendation,
        } for r in results])
        st.dataframe(
            df, hide_index=True,
            column_config={
                "Match %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
                "Model probability %": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
        fig = go.Figure(go.Bar(
            x=[r.match_pct for r in results], y=[display_name(r) for r in results],
            orientation="h", marker_color="#6366f1",
            text=[f"{r.match_pct:.0f}%" for r in results], textposition="outside",
        ))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, 110], title="Match %")
        fig.update_layout(height=max(260, 60 * len(results)), margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

    # Candidate detail
    with tab_detail:
        idx = st.selectbox("Select candidate", range(len(results)),
                           format_func=lambda i: f"{display_name(results[i])} · {results[i].resume.file_name}")
        r = results[idx]
        r_name = r.resume.name or "Name not found"
        contact = " · ".join(filter(None, [r.resume.email, r.resume.phone])) or "No contact details found"
        st.subheader(r_name)
        st.caption(contact)

        getattr(st, r.tone)(r.recommendation)

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(gauge(round(r.match_pct, 1), "Match score"), use_container_width=True)
        with g2:
            if r.model_prob is not None:
                st.plotly_chart(gauge(round(r.model_prob * 100, 1), "Model probability"), use_container_width=True)
            else:
                st.info(r.model_error or "Model prediction unavailable.")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Matched skills", f"{len(r.matched)}/{len(r.matched) + len(r.missing)}")
        m2.metric("Experience", f"{r.resume.experience_years or 0:g} yrs")
        m3.metric("Experience gap", f"{r.exp_gap:g} yrs")
        m4.metric("Semantic similarity", f"{r.semantic:.2f}")

        left, right = st.columns([1.2, 1])
        with left:
            st.markdown("**Skill coverage**")
            if r.matched or r.missing:
                st.plotly_chart(skill_chart(r.matched, r.missing), use_container_width=True)
            else:
                st.info("No required skills to compare.")
        with right:
            st.markdown("**Improvement suggestions**")
            for tip in r.suggestions:
                st.markdown(f"- {tip}")

        with st.expander("Parsed resume details"):
            st.markdown(f"**Education:** {r.resume.education_level or 'Not detected'}")
            for line in r.resume.education_lines:
                st.markdown(f"- {line}")
            st.markdown("**Projects**")
            st.markdown("\n".join(f"- {p}" for p in r.resume.projects) or "None found")
            st.markdown("**Certifications**")
            st.markdown("\n".join(f"- {c}" for c in r.resume.certifications) or "None found")
            st.markdown("**Skills detected**", unsafe_allow_html=False)
            st.markdown(pills(r.resume.skills), unsafe_allow_html=True)

        with st.expander("How the match score is calculated"):
            st.markdown(
                f"- Semantic similarity (weight 50%): **{r.semantic:.2f}** via {r.sem_method}\n"
                f"- Skill coverage (weight 40%): **{'n/a' if r.skill_coverage is None else f'{r.skill_coverage:.0%}'}**\n"
                f"- Experience coverage (weight 10%): **{r.exp_coverage:.0%}**\n\n"
                "The model probability is shown separately and is not blended into the match score."
            )

        with st.expander("Model input and notes"):
            st.dataframe(r.model_input, hide_index=True)
            st.markdown(f"Model class label: **{r.model_label if r.model_label is not None else 'n/a'}** "
                        "(meaning defined during training)")
            for n in r.notes:
                st.markdown(f"- {n}")

        if r.warnings:
            with st.expander(f"Missing or uncertain information ({len(r.warnings)})"):
                for w in r.warnings:
                    st.markdown(f"- {w}")

    # Job analysis
    with tab_job:
        st.markdown(f"**Role title:** {html.escape(job.title_guess)}")
        st.markdown(f"**Model job-role category used:** {st.session_state['job_role']}")
        st.markdown("**Required skills**")
        st.markdown(pills(job.required_skills, "hit"), unsafe_allow_html=True)
        st.markdown("**Other skills mentioned**")
        other = [s for s in job.all_skills if s not in job.required_skills]
        st.markdown(pills(other), unsafe_allow_html=True)
        st.markdown(f"**Required experience:** {job.required_years:g} years" if job.required_years
                    else "**Required experience:** not specified")
        st.markdown("**Qualifications**")
        st.markdown("\n".join(f"- {q}" for q in job.qualifications) or "None found")
        st.markdown("**Key phrases (NLP)**")
        st.markdown(pills(job.keywords) if job.keywords else "<span class='muted'>None</span>",
                    unsafe_allow_html=True)
        for w in job.warnings:
            st.warning(w)

    st.markdown(
        '<div class="disclaimer">These are screening recommendations to support human review. '
        "They are not guaranteed hiring decisions, and the model's output depends on the data it "
        "was trained on.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
"""
ResumeFit - Resume and Job Description Compatibility Analyzer
Compares a resume with a job description, finds missing skills and suggests
improvements. It does NOT predict hiring outcomes.
"""

import re
import unicodedata

import pdfplumber
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------------------------
# 1. SKILLS LIST  (edit this to match your target field)
# ----------------------------------------------------------------------
SKILLS = [
    # Programming languages
    "python", "java", "javascript", "typescript", "c++", "c#", "golang", "php",
    "ruby", "kotlin", "swift", "scala", "matlab", "bash", "r programming",
    # Web
    "html", "css", "react", "angular", "vue", "node.js", "express", "django",
    "flask", "fastapi", "spring boot", "rest api", "graphql", "bootstrap",
    "tailwind",
    # Data and databases
    "sql", "mysql", "postgresql", "mongodb", "sqlite", "redis", "oracle",
    "nosql", "data analysis", "data visualization", "data cleaning",
    "data structures", "algorithms", "etl", "excel", "power bi", "tableau",
    "pandas", "numpy", "matplotlib", "seaborn", "statistics", "big data",
    "hadoop", "spark", "kafka", "data warehousing", "business intelligence",
    "data modeling", "data integrity", "reporting", "data storytelling",
    "forecasting",
    # AI / ML
    "machine learning", "deep learning", "natural language processing",
    "computer vision", "artificial intelligence", "scikit-learn", "tensorflow",
    "keras", "pytorch", "opencv", "nltk", "spacy", "transformers",
    "generative ai", "large language models", "prompt engineering",
    "feature engineering", "model deployment", "reinforcement learning",
    "statistical modeling", "causal inference", "hypothesis testing",
    "experimental design",
    # Cloud and DevOps
    "aws", "azure", "google cloud", "docker", "kubernetes", "git", "github",
    "ci/cd", "jenkins", "linux", "terraform", "microservices", "devops",
    "cloud computing", "distributed systems", "system reliability",
    "observability", "aws lambda", "amazon ec2", "amazon s3",
    "amazon dynamodb", "amazon redshift", "amazon rds",
    # Software engineering
    "object oriented programming", "unit testing", "debugging", "agile",
    "scrum", "jira", "system design", "api development", "software testing",
    "selenium", "cybersecurity", "networking", "data structures and algorithms",
    "root cause analysis", "troubleshooting", "technical support",
    "customer support",
    # Soft skills
    "communication", "teamwork", "leadership", "problem solving",
    "critical thinking", "time management", "collaboration", "adaptability",
    "project management", "presentation", "analytical skills",
    "stakeholder management", "mentoring",
    # Business / marketing (extra)
    "seo", "content writing", "digital marketing", "social media",
    "market research", "google analytics", "crm", "salesforce", "figma",
    "ui/ux", "photoshop",
]

# Short forms that should count as the full skill name
ALIASES = {
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "ai": "artificial intelligence",
    "llm": "large language models",
    "llms": "large language models",
    "gen ai": "generative ai",
    "genai": "generative ai",
    "js": "javascript",
    "ts": "typescript",
    "nodejs": "node.js",
    "reactjs": "react",
    "react.js": "react",
    "vuejs": "vue",
    "postgres": "postgresql",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "powerbi": "power bi",
    "k8s": "kubernetes",
    "gcp": "google cloud",
    "oop": "object oriented programming",
    "oops": "object oriented programming",
    "rest apis": "rest api",
    "restful api": "rest api",
    "restful apis": "rest api",
    "cicd": "ci/cd",
    "ux": "ui/ux",
    "c sharp": "c#",
    "c plus plus": "c++",
    "bi": "business intelligence",
    "dsa": "data structures and algorithms",
    "rca": "root cause analysis",
    "s3": "amazon s3",
    "ec2": "amazon ec2",
    "rds": "amazon rds",
    "dynamodb": "amazon dynamodb",
    "redshift": "amazon redshift",
    "aws redshift": "amazon redshift",
    "aws dynamodb": "amazon dynamodb",
    "lambda": "aws lambda",
    "data modelling": "data modeling",
    "statistical modelling": "statistical modeling",
    "r language": "r programming",
    "programming in r": "r programming",
    "problem-solving": "problem solving",
    "team work": "teamwork",
    "team player": "teamwork",
    "stakeholders": "stakeholder management",
    "stakeholder": "stakeholder management",
    "visualization": "data visualization",
    "visualisation": "data visualization",
    "data visualisation": "data visualization",
    "data cleansing": "data cleaning",
    "statistical analysis": "statistics",
}

# ----------------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ----------------------------------------------------------------------


def normalize_match_text(text):
    """Normalize punctuation and formatting for reliable phrase matching."""
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    text = text.replace("\u00ad", "")
    # Join words split by a PDF line-wrap hyphen, then normalize common tech names.
    text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", text)
    text = re.sub(r"[\u2010-\u2015]", "-", text)
    replacements = (
        (r"\bc\s*\+\s*\+", "cplusplus"),
        (r"\bc\s*#", "csharp"),
        (r"\bc\s+sharp\b", "csharp"),
        (r"\bc\s+plus\s+plus\b", "cplusplus"),
        (r"\bnode\s*\.?\s*js\b", "nodejs"),
        (r"\bscikit[\s-]*learn\b", "scikitlearn"),
        (r"\bpower\s*bi\b", "powerbi"),
        (r"\bci[\s/-]+cd\b", "cicd"),
    )
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)
    text = text.replace("&", " and ")
    text = re.sub(r"[\W_]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _compile(term):
    """Match a normalized phrase without matching it inside a longer word."""
    normalized = normalize_match_text(term)
    if not normalized:
        return None
    return re.compile(
        r"(?<![a-z0-9])" + re.escape(normalized) + r"(?![a-z0-9])"
    )


def build_skill_patterns(skills, aliases):
    """Build match patterns for canonical skills and their known aliases."""
    skill_terms = {skill: [skill] for skill in skills}
    for alias, canonical in aliases.items():
        if canonical in skill_terms and alias not in skill_terms[canonical]:
            skill_terms[canonical].append(alias)
    return {
        skill: [pattern for term in terms if (pattern := _compile(term))]
        for skill, terms in skill_terms.items()
    }


PATTERNS = build_skill_patterns(SKILLS, ALIASES)


def read_pdf(uploaded_file):
    """Extract all text from an uploaded PDF."""
    text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def clean_text(text):
    """Normalize Unicode, lowercase text, and remove extra spaces."""
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_skills(text, extra_skills=None):
    """Return known skills found in text, including optional user-added terms."""
    extra_skills = [s.strip().lower() for s in (extra_skills or []) if s.strip()]
    skills = list(dict.fromkeys([*SKILLS, *extra_skills]))
    patterns = PATTERNS if not extra_skills else build_skill_patterns(skills, ALIASES)
    text = normalize_match_text(text)
    found = set()
    for skill, skill_patterns in patterns.items():
        if any(pattern.search(text) for pattern in skill_patterns):
            found.add(skill)
    return found


def similarity_score(resume_text, jd_text):
    """TF-IDF cosine similarity between resume and job description (0 to 1)."""
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform([clean_text(resume_text), clean_text(jd_text)])
        return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    except ValueError:
        return 0.0


def generate_tips(resume_text, missing, matched):
    """Rule-based improvement suggestions."""
    tips = []
    low = resume_text.lower()
    words = len(resume_text.split())

    if missing:
        top = ", ".join(sorted(missing)[:5])
        tips.append(
            f"The job description mentions skills not found in your resume "
            f"(e.g. {top}). If you genuinely have them, add them to your "
            f"skills section and show them in a project or job entry."
        )
    if not re.search(r"\d+\s?%|\d{2,}|\$\s?\d+", resume_text):
        tips.append(
            "Add numbers to your achievements, such as percentages, team "
            "sizes or amounts (e.g. 'reduced report time by 30%')."
        )

    sections = {
        "summary or objective": ["summary", "objective", "profile"],
        "skills": ["skills"],
        "education": ["education"],
        "experience or internships": ["experience", "internship", "work history"],
        "projects": ["project"],
        "certifications": ["certification", "certificate", "course"],
    }
    for name, keys in sections.items():
        if not any(k in low for k in keys):
            tips.append(f"No '{name}' section was detected. Consider adding one.")

    action_verbs = ["developed", "built", "designed", "led", "created", "implemented",
                    "improved", "analyzed", "managed", "optimized", "delivered"]
    if sum(v in low for v in action_verbs) < 3:
        tips.append(
            "Start bullet points with action verbs such as developed, built, "
            "implemented, analyzed or optimized."
        )
    if not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", resume_text):
        tips.append("No email address was detected. Make sure contact details are clear.")
    if "github" not in low and "linkedin" not in low and "portfolio" not in low:
        tips.append("Consider adding a LinkedIn, GitHub or portfolio link.")
    if words < 150:
        tips.append("Your resume looks very short. Add more detail about projects and experience.")
    elif words > 1000:
        tips.append("Your resume looks long. Aim for 1 to 2 pages with the most relevant content.")
    if not matched:
        tips.append("No skills from the job description were matched. Try using the same terms the job description uses.")
    return tips


def skill_tags(skills, color):
    """Render skills as coloured tags."""
    if not skills:
        return "<i>None</i>"
    style = (
        f"background-color:{color};color:white;padding:4px 10px;margin:3px;"
        "border-radius:12px;display:inline-block;font-size:14px;"
    )
    return " ".join(f"<span style='{style}'>{s}</span>" for s in sorted(skills))


# ----------------------------------------------------------------------
# 3. USER INTERFACE
# ----------------------------------------------------------------------
st.set_page_config(page_title="ResumeFit", page_icon="📄", layout="wide")

st.title("📄 ResumeFit")
st.subheader("Resume and Job Description Compatibility Analyzer")
st.warning(
    "This tool compares text only. It does not predict hiring decisions or "
    "outcomes. Use the results as a guide for improving your resume."
)

left, right = st.columns(2)

with left:
    st.markdown("### Your Resume")
    uploaded = st.file_uploader(
        "Upload resume (PDF)",
        type=["pdf"],
        help=(
            "Use a text-based PDF. Scanned/image-only PDFs need OCR; "
            "you can paste the resume text below instead."
        ),
    )
    pasted = st.text_area("...or paste resume text", height=250)

with right:
    st.markdown("### Job Description")
    jd_text = st.text_area("Paste the job description", height=340)
    with st.expander("Add skills missing from the built-in list (optional)"):
        custom_skills_text = st.text_area(
            "Additional skills to track",
            placeholder="snowflake, dbt, power query",
            help=(
                "Enter specific skill names from the job description, separated by commas "
                "or new lines. Avoid single letters or common words such as 'r', 'go', or 'c'."
            ),
            height=100,
        )

if st.button("Analyze", type="primary"):
    # Get resume text
    resume_text = ""
    pdf_error = False
    if uploaded is not None:
        try:
            resume_text = read_pdf(uploaded)
        except Exception:
            pdf_error = True
    if not resume_text.strip():
        resume_text = pasted

    if not resume_text.strip():
        if pdf_error:
            st.error("Could not read this PDF. Try a text-based PDF or paste the resume text instead.")
        elif uploaded is not None:
            st.error(
                "No selectable text was found in this PDF. It may be scanned; "
                "paste the resume text or use a text-based PDF."
            )
        else:
            st.error("Please upload a resume PDF or paste resume text.")
    elif not jd_text.strip():
        st.error("Please paste a job description.")
    else:
        extra_skills = [
            skill.strip().lower()
            for skill in re.split(r"[,;\n]+", custom_skills_text)
            if skill.strip()
        ]
        resume_skills = extract_skills(resume_text, extra_skills)
        jd_skills = extract_skills(jd_text, extra_skills)
        matched = resume_skills & jd_skills
        missing = jd_skills - resume_skills
        extra = resume_skills - jd_skills

        coverage = len(matched) / len(jd_skills) if jd_skills else 0.0
        similarity = similarity_score(resume_text, jd_text)

        if jd_skills:
            alignment = 0.6 * coverage + 0.4 * similarity
        else:
            alignment = similarity
            st.info(
                "No tracked skills were found in the job description. Add any "
                "missing skill names in the optional field above; for now, the "
                "score uses text similarity only."
            )

        st.markdown("---")
        st.markdown("## Results")

        c1, c2, c3 = st.columns(3)
        c1.metric("Alignment Score", f"{alignment * 100:.0f}%")
        c2.metric("Skill Coverage", f"{coverage * 100:.0f}%")
        c3.metric("Text Similarity", f"{similarity * 100:.0f}%")
        st.progress(min(max(alignment, 0.0), 1.0))
        st.caption(
            "Alignment score = 60% skill coverage + 40% text similarity. It "
            "shows how closely the wording matches. It is NOT a hiring prediction."
        )

        a, b = st.columns(2)
        with a:
            st.markdown(f"### ✅ Matched skills ({len(matched)})")
            st.markdown(skill_tags(matched, "#2e9d4f"), unsafe_allow_html=True)
        with b:
            st.markdown(f"### ❌ Missing skills ({len(missing)})")
            st.markdown(skill_tags(missing, "#d64545"), unsafe_allow_html=True)

        with st.expander("Other skills in your resume not asked for in this job description"):
            st.markdown(skill_tags(extra, "#5b6b7c"), unsafe_allow_html=True)

        st.markdown("### 💡 Areas to improve")
        for tip in generate_tips(resume_text, missing, matched):
            st.markdown(f"- {tip}")

        st.caption(
            "Skill matching uses the built-in list plus any optional skills you "
            "added. It may still miss unlisted terms, scanned PDF text, or "
            "qualifications expressed in very different wording. This score "
            "does not assess hiring outcomes."
        )

# Resume-Analyser
Resume analyser built with Streamlit that compares a resume against a job description, scores the match, and shows matched and missing skills with tips for improvement.
# Resume Analyser

A Streamlit web app that compares a resume against a job description and shows how closely they match. It scores the alignment, lists matched and missing skills, and suggests improvements.

> The score measures how closely the wording matches. It is **not** a hiring prediction.

## Features

- Upload or paste a resume and a job description
- Skill extraction from both documents
- Alignment score with a breakdown:
  - **Skill coverage**: share of the job description's skills found in the resume
  - **Text similarity**: how close the overall wording is
- Matched skills, missing skills, and extra skills on the resume that the job description did not ask for
- Improvement tips, such as a missing projects or certifications section
- Colour-coded results page with a score ring, progress bars and skill chips

## How the score works

```
Alignment score = 60% skill coverage + 40% text similarity
```

| Score | Meaning |
|---|---|
| 75% and above | Strong match |
| 50-74% | Partial match |
| 25-49% | Weak match |
| Below 25% | Poor match |

Text similarity from word overlap is naturally low, even for good matches (30-50% is typical), so overall scores for strong resumes land lower than you might expect.

## Project structure

```
.
├── app.py              # Streamlit app: input, analysis, results
├── ui.py               # Styling and results rendering (score ring, chips, tabs)
├── requirements.txt
└── README.md
```

Adjust the file names above to match your repository.

## Getting started

### Prerequisites

- Python 3.9 or newer

### Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Run

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Using the UI module

`ui.py` renders the results page. Call `inject_css()` once, then `render_results()` with the values your analyser produces:

```python
from ui import inject_css, render_results

inject_css()

render_results(
    alignment=59, coverage=77, similarity=32,
    matched=["python", "docker", "aws"],
    missing=["ci/cd", "kubernetes", "terraform"],
    extra=["pytest", "git"],
    tips=["Add a projects section.", "Add certifications."],
)
```

All scores are integers from 0 to 100.

## Testing

Four sample job descriptions and resumes are provided for testing, covering strong, partial, weak and cross-domain matches. Expected score ranges:

| Resume | Job description | Expected score |
|---|---|---|
| Backend engineer | Backend Software Engineer | High (strong match) |
| Data scientist | Data Scientist | Moderate to high |
| Junior marketer | Digital Marketing Manager | Low |
| Android developer | Full Stack Developer | Low to moderate |

Also try cross-matches (for example the backend resume against the full stack job description), a resume stuffed with keywords and no real experience, and the same resume as PDF, DOCX and plain text.

## Known limitations

- Skills are matched as literal terms, so synonyms can be missed (for example, "GitHub Actions" is not treated as "CI/CD")
- Optional skills count the same as required skills
- Related skills get no partial credit (for example, SQL when PostgreSQL is asked for)
- Word-overlap similarity does not capture meaning

## Roadmap

- [ ] Synonym and alias handling for skills
- [ ] Separate required and nice-to-have skills
- [ ] Semantic similarity with sentence embeddings
- [ ] Compare several resumes against one job description
- [ ] Downloadable PDF report

## Tech stack

- Python
- Streamlit

## License

Add your preferred license here, for example MIT.

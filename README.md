# Resume–Job Suitability Evaluation System

**AI-Powered Candidate Screening and Job Matching**

A web dashboard for the CampusPe AI/ML internship assignment. A user uploads a resume PDF or pastes resume text, adds a job description, and receives a suitability score, category, skill match, experience and qualification assessments, and an explanation.

## Included in this ZIP

- Flask web application with PDF upload and resume-text input
- Responsive HTML, CSS and JavaScript interface
- `ml_pipeline.py` with the Logistic Regression + TF-IDF prediction wrapper and hybrid scoring logic discussed during setup
- Input validation, PDF text extraction, and JSON API

**Important:** `best_model.pkl` and `tfidf_vectorizer.pkl` are not included because they were not present in the supplied frontend ZIP. Copy your two trained files into this project folder before running the application. Also, the included `ml_pipeline.py` is reconstructed from the code and scoring details shared in our conversation; compare it with your original Colab notebook and replace any differing preprocessing, skill vocabulary, experience extraction, or scoring logic before submitting the project. The hybrid score is a heuristic and should be described as such, not as a validated hiring decision.

## Project structure

```
CampusPe_Resume_Job_Suitability_Frontend/
├── app.py               # Flask routes, model loading, PDF extraction, validation
├── ml_pipeline.py       # Prediction and hybrid scoring functions
├── requirements.txt
├── README.md
├── .gitignore
├── templates/
│   └── index.html       # Dashboard page
├── static/
│   ├── style.css        # Responsive styling
│   └── script.js        # Form handling, API call, rendering
├── best_model.pkl       # YOU add this (git-ignored)
└── tfidf_vectorizer.pkl # YOU add this (git-ignored)
```

`ml_pipeline.py` is an extra file beyond the minimum layout. It exists so that your existing functions are kept in one clearly separated module instead of being mixed into the Flask code.

## Setup

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` pins `scikit-learn==1.6.1` as a starting point. Confirm the exact scikit-learn version used when you trained/saved the pickle files; loading them with a different version can fail or give different results. If needed, change the pin to match your training environment. If your notebook functions use other libraries (for example `nltk` or `spacy`), add them to `requirements.txt`, and download any data they need (for example `python -m nltk.downloader stopwords`).

### 2. Place your trained model files

Copy these two existing files into the project root, next to `app.py`:

- `best_model.pkl` (Logistic Regression)
- `tfidf_vectorizer.pkl` (TF-IDF vectorizer)

They are listed in `.gitignore`, so they are not uploaded to GitHub. Only load pickle files you created or trust, because unpickling can execute code.

### 3. Check the ML pipeline

The included `ml_pipeline.py` provides a working integration structure based on the implementation details shared in the conversation. Before final submission, compare it against your Colab notebook. In particular, verify the text-cleaning steps, skill vocabulary, experience extraction, class labels, hybrid weights and thresholds. If they differ, use the notebook implementation so your web app reproduces your reported experiments.

`app.py` loads the two pickles and makes them available inside `ml_pipeline.py` as module variables (`model`, `best_model`, `clf`, `lr_model` and `tfidf`, `tfidf_vectorizer`, `vectorizer`, `tfidf_vec`).

### 4. Run the application

```bash
python app.py
```

Open <http://127.0.0.1:5000> in your browser.

## How the frontend connects to the ML code

```
Browser (index.html + script.js)
   │  POST /api/evaluate   (multipart form: PDF file or resume text, job description)
   ▼
app.py
   ├─ validates input, extracts text from the PDF with pypdf
   ├─ calls  ml_pipeline.predict_hybrid(resume_text, job_description)   ← your existing function
   └─ converts the returned values to JSON (no scoring logic is added)
   ▼
Browser renders: score (0–100), category, matched skills, missing skills,
                 experience assessment, qualification assessment, explanation
```

### Routes

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Serves the dashboard |
| `/api/health` | GET | Reports whether model files and your functions are in place |
| `/api/evaluate` | POST | Fields: `input_mode` (`pdf` or `text`), `resume_pdf` or `resume_text`, `job_description` |

### What `predict_hybrid()` should return

The score should already be on a 0–100 scale (it is displayed as is, limited to that range). Return either:

- a **dict** with these keys (the first name in each row is preferred, alternatives are also accepted):

  | Field | Accepted keys |
  |---|---|
  | Score | `suitability_score`, `score`, `final_score`, `hybrid_score` |
  | Category | `suitability_category`, `suitability`, `category`, `label`, `prediction` |
  | Matched skills | `matched_skills`, `matched` |
  | Missing skills | `missing_skills`, `missing_detected_job_skills`, `missing_job_skills`, `missing` |
  | Experience | `experience_assessment`, `experience` |
  | Qualification | `qualification_assessment`, `qualification` |
  | Explanation | `explanation`, `reason`, `reasoning` |

- or a **tuple/list** in the order: score, category, matched skills, missing skills, experience assessment, qualification assessment, explanation.

Skills may be lists, sets or a single string. Experience, qualification and explanation may be strings, lists or dicts. If your function uses other key names, edit `KEY_ALIASES` in `app.py`.

## Input validation

- PDF only (`.pdf`), up to 5 MB, and must be a real PDF with selectable text. Scanned image PDFs and password-protected PDFs get a clear error.
- Resume of at least 50 characters, job description of at least 30 characters, each at most 50,000 characters.
- Missing fields, bad files, setup problems and prediction failures each show a specific message in the interface.

## Testing status

The HTML, CSS, JavaScript and Flask routes were checked for syntax and wiring. The integration with your real model files and your real `predict_hybrid()` could **not** be tested by the person who built the frontend, because those functions were not supplied. Please run the app with your files and test it:

1. Paste resume text and a job description. Confirm that the score matches what `predict_hybrid()` gives in your notebook.
2. Upload a text-based PDF resume and repeat.
3. Try empty fields, a non-PDF file and a very short resume to see the error messages.

## Technology

Python, Flask, pypdf, scikit-learn 1.6.1 (to load the saved model), HTML5, CSS3 and vanilla JavaScript. No JavaScript framework is required. The page loads two Google Fonts and falls back to system fonts when offline.

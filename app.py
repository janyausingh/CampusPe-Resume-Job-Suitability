"""
app.py - Flask integration layer for the Resume-Job Suitability Evaluation System.

This file contains NO machine-learning logic. It:
  1. loads your existing best_model.pkl and tfidf_vectorizer.pkl,
  2. hands them to ml_pipeline.py (where your existing functions live),
  3. extracts text from uploaded PDFs and validates input,
  4. calls your predict_hybrid() and returns its output to the frontend as JSON.
"""

import io
import logging
import math
import pickle
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from pypdf import PdfReader

import ml_pipeline

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"

MODEL_ALIASES = ("model", "best_model", "clf", "lr_model")
VECTORIZER_ALIASES = ("tfidf", "tfidf_vectorizer", "vectorizer", "tfidf_vec")

MAX_PDF_BYTES = 5 * 1024 * 1024  # 5 MB
MIN_RESUME_CHARS = 50
MIN_JOB_CHARS = 30
MAX_TEXT_CHARS = 50_000

# Names accepted for each field if predict_hybrid() returns a dict.
KEY_ALIASES = {
    "score": ("suitability_score", "score", "final_score", "hybrid_score"),
    "category": ("suitability_category", "suitability", "category", "label", "prediction"),
    "matched_skills": ("matched_skills", "matched"),
    "missing_skills": ("missing_skills", "missing_detected_job_skills",
                       "missing_job_skills", "missing"),
    "experience": ("experience_assessment", "experience"),
    "qualification": ("qualification_assessment", "qualification"),
    "explanation": ("explanation", "reason", "reasoning"),
}
# Order used if predict_hybrid() returns a tuple/list.
TUPLE_ORDER = ("score", "category", "matched_skills", "missing_skills",
               "experience", "qualification", "explanation")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_PDF_BYTES + 512 * 1024
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("suitability")


class InputError(Exception):
    """Raised for problems the user can fix (bad input)."""


class SetupError(Exception):
    """Raised when the server is not fully set up (missing model files, etc.)."""


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def _load_pickle(path: Path):
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except pickle.UnpicklingError:
        import joblib  # the file may have been saved with joblib.dump
        return joblib.load(path)


def load_artifacts():
    """Load the two existing pickles and expose them to ml_pipeline.py."""
    missing = [p.name for p in (MODEL_PATH, VECTORIZER_PATH) if not p.exists()]
    if missing:
        return f"Missing file(s) in the project folder: {', '.join(missing)}"
    try:
        model = _load_pickle(MODEL_PATH)
        vectorizer = _load_pickle(VECTORIZER_PATH)
    except Exception as exc:  # noqa: BLE001 - report any load failure
        log.exception("Could not load model files")
        return f"Could not load the model files: {exc}"
    for name in MODEL_ALIASES:
        setattr(ml_pipeline, name, model)
    for name in VECTORIZER_ALIASES:
        setattr(ml_pipeline, name, vectorizer)
    log.info("Loaded %s and %s", MODEL_PATH.name, VECTORIZER_PATH.name)
    return None


ARTIFACT_ERROR = load_artifacts()


def pipeline_is_placeholder() -> bool:
    return any(
        getattr(getattr(ml_pipeline, fn, None), "_is_placeholder", False)
        for fn in ("clean_text", "extract_skills", "extract_experience", "predict_hybrid")
    )


def setup_problem():
    if ARTIFACT_ERROR:
        return ARTIFACT_ERROR
    if pipeline_is_placeholder():
        return ("ml_pipeline.py does not contain your prediction functions yet. "
                "See the README, step 3.")
    return None


# --------------------------------------------------------------------------- #
# Input handling
# --------------------------------------------------------------------------- #
def extract_pdf_text(file_storage) -> str:
    filename = (file_storage.filename or "").lower()
    if not filename.endswith(".pdf"):
        raise InputError("The uploaded file must be a PDF (.pdf).")
    data = file_storage.read()
    if not data:
        raise InputError("The uploaded PDF is empty.")
    if len(data) > MAX_PDF_BYTES:
        raise InputError("The PDF is larger than 5 MB. Upload a smaller file.")
    if not data.lstrip().startswith(b"%PDF"):
        raise InputError("That file is not a valid PDF.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:  # noqa: BLE001
                raise InputError("The PDF is password-protected. Remove the password and try again.")
        text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    except InputError:
        raise
    except Exception:  # noqa: BLE001
        log.exception("PDF parsing failed")
        raise InputError("The PDF could not be read. It may be corrupted.")
    if not text:
        raise InputError("No selectable text was found in this PDF. It may be a scanned image. "
                         "Use a text-based PDF or paste the resume text instead.")
    return text


def get_inputs():
    mode = request.form.get("input_mode", "text")
    job = (request.form.get("job_description") or "").strip()

    if mode == "pdf":
        upload = request.files.get("resume_pdf")
        if upload is None or not upload.filename:
            raise InputError("Choose a resume PDF to upload, or switch to Enter text.")
        resume = extract_pdf_text(upload)
    else:
        resume = (request.form.get("resume_text") or "").strip()
        if not resume:
            raise InputError("Enter the resume text, or switch to Upload PDF.")

    if len(resume) < MIN_RESUME_CHARS:
        raise InputError(f"The resume is too short. Provide at least {MIN_RESUME_CHARS} characters.")
    if not job:
        raise InputError("Enter the job description.")
    if len(job) < MIN_JOB_CHARS:
        raise InputError(f"The job description is too short. Provide at least {MIN_JOB_CHARS} characters.")
    if len(resume) > MAX_TEXT_CHARS or len(job) > MAX_TEXT_CHARS:
        raise InputError(f"Text is limited to {MAX_TEXT_CHARS:,} characters per field.")
    return resume, job


# --------------------------------------------------------------------------- #
# Output handling (maps your predict_hybrid() output to JSON; no scoring here)
# --------------------------------------------------------------------------- #
def jsonable(value):
    """Convert numpy types, sets, etc. into JSON-safe Python values."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(jsonable(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "tolist"):  # numpy arrays and scalars
        return jsonable(value.tolist())
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, int):
        return value
    return str(value)


def as_list(value):
    value = jsonable(value)
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        return list(value.keys())
    return [str(value)]


def normalize_result(raw):
    if isinstance(raw, dict):
        fields = {}
        for field, names in KEY_ALIASES.items():
            fields[field] = next((raw[n] for n in names if n in raw), None)
    elif isinstance(raw, (tuple, list)) and len(raw) >= len(TUPLE_ORDER):
        fields = dict(zip(TUPLE_ORDER, raw))
    else:
        raise SetupError("predict_hybrid() returned an unsupported format. It must return a dict "
                         "or a tuple in the order described in ml_pipeline.py.")

    try:
        score = float(fields["score"])
    except (TypeError, ValueError):
        raise SetupError("predict_hybrid() did not return a numeric suitability score.")
    if math.isnan(score):
        raise SetupError("predict_hybrid() returned a score of NaN.")

    return {
        "score": round(max(0.0, min(100.0, score)), 1),
        "category": None if fields["category"] is None else str(jsonable(fields["category"])),
        "matched_skills": as_list(fields["matched_skills"]),
        "missing_skills": as_list(fields["missing_skills"]),
        "experience": jsonable(fields["experience"]),
        "qualification": jsonable(fields["qualification"]),
        "explanation": jsonable(fields["explanation"]),
    }


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    problem = setup_problem()
    return jsonify({"ready": problem is None, "message": problem})


@app.post("/api/evaluate")
def evaluate():
    try:
        problem = setup_problem()
        if problem:
            raise SetupError(problem)
        resume, job = get_inputs()
        raw = ml_pipeline.predict_hybrid(resume, job)  # YOUR existing function
        return jsonify({"ok": True, "result": normalize_result(raw)})
    except InputError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except SetupError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503
    except Exception:  # noqa: BLE001
        log.exception("predict_hybrid() failed")
        return jsonify({"ok": False,
                        "error": "The prediction failed. Check the terminal running Flask for details."}), 500


@app.errorhandler(413)
def too_large(_):
    return jsonify({"ok": False, "error": "The upload is too large. The limit is 5 MB."}), 413


if __name__ == "__main__":
    if ARTIFACT_ERROR:
        log.warning(ARTIFACT_ERROR)
    app.run(host="127.0.0.1", port=5000, debug=True)

"""ML pipeline for the CampusPe Resume--Job Suitability application.

Uses the already-trained Logistic Regression model and TF-IDF vectorizer.
No training takes place in this file. app.py loads the .pkl files and injects
those objects into the aliases below.
"""

import re

# These variables are populated by app.py. Do not replace them with new models.
model = best_model = clf = lr_model = None
tfidf = tfidf_vectorizer = vectorizer = tfidf_vec = None

# Keep this skill vocabulary consistent with the one used in the notebook.
SKILL_LIST = [
    "python", "java", "c++", "c#", "sql", "machine learning",
    "deep learning", "ai", "data analysis", "data science", "excel",
    "power bi", "tableau", "html", "css", "javascript", "react",
    "node.js", "django", "flask", "communication", "project management",
    "accounting", "financial analysis", "risk management", "auditing",
    "marketing", "sales", "cloud", "aws", "azure", "docker",
    "tensorflow", "pytorch"
]


def clean_text(text):
    """Apply the same basic text cleaning used during model preparation."""
    text = str(text or "").lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _skill_pattern(skill):
    """Match a skill as a phrase, avoiding partial-word matches."""
    escaped = re.escape(skill.lower())
    return re.compile(r"(?<![a-z0-9])" + escaped + r"(?![a-z0-9])", re.IGNORECASE)


_SKILL_PATTERNS = {skill: _skill_pattern(skill) for skill in SKILL_LIST}


def extract_skills(text):
    """Return detected skills from the configured vocabulary."""
    text = str(text or "").lower()
    return sorted(skill for skill, pattern in _SKILL_PATTERNS.items()
                  if pattern.search(text))


def extract_experience(text):
    """Extract the largest explicit years-of-experience value (0--50).

    Returns None when no clear value is found. A missing value is not treated
    as zero years of experience.
    """
    text = str(text or "").lower()
    pattern = r"(\d{1,2}(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b"
    values = []
    for value in re.findall(pattern, text):
        try:
            years = float(value)
            if 0 <= years <= 50:
                values.append(years)
        except ValueError:
            continue
    return max(values) if values else None


def _get_model():
    selected = best_model or model or clf or lr_model
    if selected is None:
        raise RuntimeError("The trained model was not loaded. Check best_model.pkl.")
    return selected


def _get_vectorizer():
    selected = vectorizer or tfidf_vectorizer or tfidf or tfidf_vec
    if selected is None:
        raise RuntimeError("The TF-IDF vectorizer was not loaded. Check tfidf_vectorizer.pkl.")
    return selected


def predict(resume, job_description):
    """Return the original ML classification and probabilities as a dict."""
    resume_clean = clean_text(resume)
    jd_clean = clean_text(job_description)
    combined_text = resume_clean + " " + jd_clean
    features = _get_vectorizer().transform([combined_text])
    trained_model = _get_model()
    predicted_label = str(trained_model.predict(features)[0])

    probabilities = trained_model.predict_proba(features)[0]
    class_probabilities = dict(zip(trained_model.classes_, probabilities))
    model_score = (
        float(class_probabilities.get("Good Fit", 0.0)) * 100.0
        + float(class_probabilities.get("Potential Fit", 0.0)) * 50.0
    )
    return {
        "predicted_label": predicted_label,
        "model_score": round(model_score, 2),
        "class_probabilities": {
            str(label): float(probability)
            for label, probability in class_probabilities.items()
        }
    }


def predict_hybrid(resume, job_description):
    """Combine model, skill, experience and qualification scores.

    Weights retained from the user's existing hybrid implementation:
    ML 40%, skills 30%, experience 20%, qualifications 10%.
    Thresholds: >=70 Suitable; >=45 Partially Suitable; otherwise Unsuitable.
    """
    resume_clean = clean_text(resume)
    jd_clean = clean_text(job_description)

    ml_result = predict(resume, job_description)
    model_score = ml_result["model_score"]

    resume_skills = set(extract_skills(resume_clean))
    job_skills = set(extract_skills(jd_clean))
    matched_skills = sorted(resume_skills & job_skills)
    missing_skills = sorted(job_skills - resume_skills)

    if job_skills:
        skill_score = len(matched_skills) / len(job_skills) * 100.0
    else:
        skill_score = 50.0  # Neutral when no job skills are detected.

    resume_exp = extract_experience(resume_clean)
    job_exp = extract_experience(jd_clean)
    if resume_exp is None or job_exp is None:
        experience_score = 50.0
        experience_note = "Insufficient experience information; no mismatch assumed."
    elif resume_exp >= job_exp:
        experience_score = 100.0
        experience_note = (
            f"Meets detected experience requirement ({resume_exp:g} years vs "
            f"{job_exp:g} years required)."
        )
    else:
        experience_score = max(0.0, resume_exp / job_exp * 100.0)
        experience_note = (
            f"Below detected experience requirement ({resume_exp:g} years vs "
            f"{job_exp:g} years required)."
        )

    qualification_terms = [
        "bachelor", "master", "degree", "phd", "diploma",
        "b.tech", "m.tech", "mba"
    ]
    resume_qualifications = [term for term in qualification_terms if term in resume_clean]
    job_qualifications = [term for term in qualification_terms if term in jd_clean]

    if not job_qualifications:
        qualification_score = 50.0
        qualification_note = "No qualification requirement detected in the job description."
    elif resume_qualifications:
        qualification_score = 100.0
        qualification_note = (
            "Qualification-related terms appear in both texts; verify the actual "
            "degree and whether it meets the job requirement."
        )
    else:
        qualification_score = 0.0
        qualification_note = "No matching qualification term was detected in the resume."

    final_score = (
        model_score * 0.40
        + skill_score * 0.30
        + experience_score * 0.20
        + qualification_score * 0.10
    )
    final_score = round(max(0.0, min(100.0, final_score)), 2)

    if final_score >= 70:
        category = "Suitable"
    elif final_score >= 45:
        category = "Partially Suitable"
    else:
        category = "Unsuitable"

    explanation = (
        f"The hybrid score is {final_score}/100. The model's predicted class was "
        f"{ml_result['predicted_label']}. {len(matched_skills)} of "
        f"{len(job_skills)} detected job skills matched. The score combines "
        "the ML model (40%), detected skill overlap (30%), experience (20%) "
        "and qualification keyword assessment (10%). This is decision support, "
        "not a hiring decision; keyword checks do not verify credentials or "
        "whether a missing skill is mandatory."
    )

    return {
        "suitability_score": final_score,
        "suitability": category,
        "model_score": round(model_score, 2),
        "skill_score": round(skill_score, 2),
        "experience_score": round(experience_score, 2),
        "qualification_score": round(qualification_score, 2),
        "predicted_label": ml_result["predicted_label"],
        "matched_skills": matched_skills,
        "missing_detected_job_skills": missing_skills,
        "experience_assessment": experience_note,
        "qualification_assessment": qualification_note,
        "explanation": explanation
    }

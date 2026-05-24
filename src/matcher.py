"""Job-description ↔ resume matching using TF-IDF + cosine similarity."""
from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocess import clean_text, extract_skills


@dataclass
class MatchResult:
    name: str
    score: float          # 0–100
    matched_skills: list[str]
    missing_skills: list[str]


def score_resumes(
    job_description: str,
    resumes: list[tuple[str, str]],   # [(name, raw_text), ...]
) -> list[MatchResult]:
    """Rank resumes against a JD. Higher score = better fit."""
    if not resumes:
        return []

    jd_clean = clean_text(job_description)
    resume_clean = [clean_text(r[1]) for r in resumes]

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    matrix = vec.fit_transform([jd_clean] + resume_clean)

    sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    jd_skills = set(extract_skills(job_description))

    results: list[MatchResult] = []
    for (name, raw), sim in zip(resumes, sims):
        r_skills = set(extract_skills(raw))
        matched = sorted(jd_skills & r_skills)
        missing = sorted(jd_skills - r_skills)
        results.append(
            MatchResult(
                name=name,
                score=round(float(sim) * 100, 2),
                matched_skills=matched,
                missing_skills=missing,
            )
        )
    results.sort(key=lambda r: r.score, reverse=True)
    return results

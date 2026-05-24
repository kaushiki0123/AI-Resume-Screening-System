"""Text cleaning, tokenisation, and lightweight skill extraction."""
from __future__ import annotations

import re
import string
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


def _ensure_nltk() -> None:
    for pkg in ("stopwords", "wordnet", "omw-1.4", "punkt"):
        try:
            nltk.data.find(f"corpora/{pkg}" if pkg != "punkt" else "tokenizers/punkt")
        except LookupError:
            nltk.download(pkg, quiet=True)


_ensure_nltk()


@lru_cache(maxsize=1)
def _stopwords() -> set[str]:
    return set(stopwords.words("english"))


@lru_cache(maxsize=1)
def _lemmatizer() -> WordNetLemmatizer:
    return WordNetLemmatizer()


URL_RE = re.compile(r"http\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+")
NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s+#.]")
MULTISPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalise resume text for vectorisation."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = NON_ALPHA_RE.sub(" ", text)
    text = MULTISPACE_RE.sub(" ", text).strip()

    lem = _lemmatizer()
    sw = _stopwords()
    tokens = [
        lem.lemmatize(tok)
        for tok in text.split()
        if tok not in sw and tok not in string.punctuation and len(tok) > 1
    ]
    return " ".join(tokens)


SKILL_KEYWORDS = [
    # Programming
    "python", "java", "c++", "c#", "javascript", "typescript", "go", "rust",
    "ruby", "php", "scala", "kotlin", "swift", "r", "matlab",
    # Data / ML
    "machine learning", "deep learning", "nlp", "computer vision",
    "scikit-learn", "tensorflow", "pytorch", "keras", "pandas", "numpy",
    "spark", "hadoop", "tableau", "power bi", "excel", "statistics",
    # Web
    "react", "angular", "vue", "node.js", "django", "flask", "fastapi",
    "spring", "express", "html", "css", "tailwind", "bootstrap",
    # Cloud / DevOps
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "jenkins",
    "ci/cd", "linux", "git", "github",
    # DB
    "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
    # Soft
    "communication", "leadership", "teamwork", "problem solving", "agile",
    "scrum",
]


def extract_skills(text: str) -> list[str]:
    """Return the subset of known skills present in the (raw) text."""
    if not isinstance(text, str):
        return []
    lower = text.lower()
    found = []
    for skill in SKILL_KEYWORDS:
        if skill in lower:
            found.append(skill)
    # de-dup preserving order
    seen = set()
    return [s for s in found if not (s in seen or seen.add(s))]

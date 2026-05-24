"""Intelligent Resume Screening System — Streamlit app."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.file_parser import parse_uploaded_file
from src.matcher import score_resumes
from src.preprocess import clean_text, extract_skills

# NEW IMPORTS
from src.ats import calculate_ats_score
from src.keywords import extract_keywords
from src.skill_gap import find_missing_skills

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

st.set_page_config(
    page_title="Intelligent Resume Screening System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------- #
# Model loading (cached)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def load_artifacts():
    clf_p = MODELS_DIR / "classifier.pkl"
    vec_p = MODELS_DIR / "tfidf_vectorizer.pkl"
    le_p = MODELS_DIR / "label_encoder.pkl"

    if not (clf_p.exists() and vec_p.exists() and le_p.exists()):
        return None

    return {
        "clf": joblib.load(clf_p),
        "vec": joblib.load(vec_p),
        "le": joblib.load(le_p),
    }


@st.cache_data(show_spinner=False)
def load_metrics():
    p = MODELS_DIR / "metrics.json"

    if not p.exists():
        return None

    return json.loads(p.read_text())


def predict_category(text: str, artifacts):

    cleaned = clean_text(text)

    X = artifacts["vec"].transform([cleaned])

    clf = artifacts["clf"]
    le = artifacts["le"]

    pred = clf.predict(X)[0]

    label = le.inverse_transform([pred])[0]

    probs = None

    if hasattr(clf, "predict_proba"):

        p = clf.predict_proba(X)[0]

        probs = {
            le.classes_[i]: float(p[i])
            for i in np.argsort(p)[::-1][:5]
        }

    elif hasattr(clf, "decision_function"):

        d = clf.decision_function(X)[0]

        d = np.atleast_1d(d)

        e = np.exp(d - d.max())

        p = e / e.sum()

        probs = {
            le.classes_[i]: float(p[i])
            for i in np.argsort(p)[::-1][:5]
        }

    return label, probs


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("🧠 Resume Screener")

page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Home",
        "📄 Classify Resume",
        "🎯 Match vs Job Description",
        "📊 Model Performance",
    ],
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Built with Python, NLP, Scikit-learn & Streamlit.\n\n"
    "Train the model with:\n```bash\npython -m src.train_model\n```"
)

artifacts = load_artifacts()
metrics = load_metrics()


# --------------------------------------------------------------------------- #
# Home Page
# --------------------------------------------------------------------------- #
def page_home():

    st.title("Intelligent Resume Screening System")

    st.markdown(
        """
        Screen, classify and rank resumes automatically using NLP and Machine Learning.

        ## Features

        - 📄 Resume Category Prediction
        - 🎯 Job Description Matching
        - 📊 ATS Score Analysis
        - 🔍 Keyword Extraction
        - 🧠 Skill Gap Analysis
        - 📈 Model Performance Dashboard
        """
    )

    if metrics:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Best Model", metrics["best_model"])

        c2.metric(
            "Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        c3.metric(
            "Weighted F1",
            f"{metrics['f1_weighted'] * 100:.2f}%"
        )

        c4.metric(
            "Categories",
            metrics["n_classes"]
        )

    else:

        st.warning(
            "Train model first using:\n"
            "`python -m src.train_model`"
        )


# --------------------------------------------------------------------------- #
# Resume Classification Page
# --------------------------------------------------------------------------- #
def page_classify():

    st.title("📄 Resume Analysis")
    st.markdown(
    """
    Upload your resume and analyze:

    - ATS compatibility
    - Resume category
    - Keywords
    - Missing skills
    - JD matching
    """
)

    if not artifacts:

        st.error(
            "Model artifacts missing. "
            "Run `python -m src.train_model` first."
        )

        return

    src = st.radio(
        "Input Method",
        ["Upload file", "Paste text"],
        horizontal=True,
    )

    resume_text = ""

    if src == "Upload file":

        up = st.file_uploader(
            "Upload Resume",
            type=["pdf", "docx", "txt"]
        )

        if up is not None:

            try:

                resume_text = parse_uploaded_file(
                    up.name,
                    up.read()
                )

                st.success(
                    f"Parsed {up.name}"
                )

            except Exception as e:

                st.error(
                    f"Failed to read file: {e}"
                )

    else:

        resume_text = st.text_area(
            "Paste Resume Text",
            height=300
        )

    # NEW JOB DESCRIPTION INPUT
    jd_text = st.text_area(
        "Paste Job Description (Optional)",
        height=200
    )

    if st.button(
        "🚀 Analyze Resume",
        type="primary",
        disabled=not resume_text.strip()
    ):

        with st.spinner("Analyzing Resume..."):

            label, probs = predict_category(
                resume_text,
                artifacts
            )

            skills = extract_skills(resume_text)

            # ATS SCORE
            ats_score, matched_skills = calculate_ats_score(
                resume_text
            )

            # KEYWORDS
            keywords = extract_keywords(resume_text)

            # SKILL GAP
            missing_skills = []

            if jd_text.strip():

                missing_skills = find_missing_skills(
                    resume_text,
                    jd_text
                )

        # ---------------------------------------------------------------- #
        # RESULTS
        # ---------------------------------------------------------------- #

        st.subheader("📊 Resume Analysis Result")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Predicted Category",
            label
        )

        c2.metric(
            "ATS Score",
            f"{ats_score}/100"
        )

        c3.metric(
            "Skills Found",
            len(skills)
        )

        # ---------------------------------------------------------------- #
        # EXTRACTED SKILLS
        # ---------------------------------------------------------------- #

        st.subheader("🛠 Extracted Skills")

        if skills:

            st.write(
                " ".join(
                    f"`{s}`"
                    for s in skills
                )
            )

        else:

            st.warning(
                "No known skills detected."
            )

        # ---------------------------------------------------------------- #
        # ATS MATCHED SKILLS
        # ---------------------------------------------------------------- #

        st.subheader("✅ ATS Matched Skills")

        if matched_skills:

            st.write(
                " ".join(
                    f"`{s}`"
                    for s in matched_skills
                )
            )

        else:

            st.warning(
                "No ATS skills matched."
            )

        # ---------------------------------------------------------------- #
        # KEYWORD EXTRACTION
        # ---------------------------------------------------------------- #

        st.subheader("🔍 Top Keywords")

        keyword_df = pd.DataFrame(
            keywords,
            columns=["Keyword", "Frequency"]
        )

        st.dataframe(
            keyword_df,
            use_container_width=True,
            hide_index=True
        )

        fig_keywords = px.bar(
            keyword_df,
            x="Keyword",
            y="Frequency",
            title="Keyword Frequency"
        )

        st.plotly_chart(
            fig_keywords,
            use_container_width=True
        )

        # ---------------------------------------------------------------- #
        # SKILL GAP ANALYSIS
        # ---------------------------------------------------------------- #

        if jd_text.strip():

            st.subheader("🧠 Skill Gap Analysis")

            if missing_skills:

                st.error(
                    "Missing Skills: "
                    + ", ".join(missing_skills)
                )

            else:

                st.success(
                    "No major skill gaps found."
                )

        # ---------------------------------------------------------------- #
        # MODEL CONFIDENCE
        # ---------------------------------------------------------------- #

        if probs:

            st.subheader("📈 Prediction Confidence")

            df = pd.DataFrame(
                {
                    "Category": list(probs.keys()),
                    "Confidence": list(probs.values()),
                }
            )

            fig = px.bar(
                df,
                x="Confidence",
                y="Category",
                orientation="h",
                text_auto=".2%",
                title="Top-5 Prediction Confidence"
            )

            fig.update_layout(
                yaxis={
                    "categoryorder": "total ascending"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # ---------------------------------------------------------------- #
        # CLEANED TEXT
        # ---------------------------------------------------------------- #

        with st.expander("View Cleaned Resume Text"):

            st.code(
                clean_text(resume_text)[:2000]
            )


# --------------------------------------------------------------------------- #
# JD Matching Page
# --------------------------------------------------------------------------- #
def page_match():

    st.title("🎯 Match Resumes Against Job Description")

    jd = st.text_area(
        "Paste Job Description",
        height=200
    )

    ups = st.file_uploader(
        "Upload Resumes",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    if st.button(
        "🔎 Rank Resumes",
        type="primary",
        disabled=not (jd.strip() and ups)
    ):

        resumes = []

        for up in ups:

            try:

                text = parse_uploaded_file(
                    up.name,
                    up.read()
                )

                resumes.append((up.name, text))

            except Exception as e:

                st.warning(
                    f"Skipped {up.name}: {e}"
                )

        if not resumes:

            st.error(
                "No resumes could be parsed."
            )

            return

        results = score_resumes(
            jd,
            resumes
        )

        df = pd.DataFrame(
            [
                {
                    "Resume": r.name,
                    "Match Score (%)": r.score,
                    "Matched Skills":
                        ", ".join(r.matched_skills),
                    "Missing Skills":
                        ", ".join(r.missing_skills),
                }
                for r in results
            ]
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            df.sort_values("Match Score (%)"),
            x="Match Score (%)",
            y="Resume",
            orientation="h",
            color="Match Score (%)",
            text="Match Score (%)",
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# --------------------------------------------------------------------------- #
# Metrics Page
# --------------------------------------------------------------------------- #
def page_metrics():

    st.title("📊 Model Performance")

    if not metrics:

        st.warning(
            "Train model first."
        )

        return

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    c2.metric(
        "Precision",
        f"{metrics['precision_weighted'] * 100:.2f}%"
    )

    c3.metric(
        "Recall",
        f"{metrics['recall_weighted'] * 100:.2f}%"
    )

    c4.metric(
        "F1 Score",
        f"{metrics['f1_weighted'] * 100:.2f}%"
    )

    st.subheader("Algorithm Comparison")

    comp = pd.DataFrame(
        metrics["comparison"]
    ).T.reset_index()

    comp.columns = [
        "Algorithm",
        "Accuracy",
        "Precision",
        "Recall",
        "F1"
    ]

    st.dataframe(
        comp,
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        comp.melt(
            id_vars="Algorithm",
            var_name="Metric",
            value_name="Score",
        ),
        x="Algorithm",
        y="Score",
        color="Metric",
        barmode="group",
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #
if page.startswith("🏠"):
    page_home()

elif page.startswith("📄"):
    page_classify()

elif page.startswith("🎯"):
    page_match()

elif page.startswith("📊"):
    page_metrics()
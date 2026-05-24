"""Train resume-category classifier and persist artifacts to ./models."""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from .preprocess import clean_text

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "UpdatedResumeDataSet.csv"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
SAMPLE_ROWS = [
    ("Data Science", "Experienced data scientist skilled in Python, pandas, scikit-learn, machine learning, deep learning, NLP and SQL. Built recommendation systems and predictive models using TensorFlow and PyTorch."),
    ("Data Science", "Data scientist with expertise in statistics, regression, classification, clustering, Python, R, Tableau, Power BI and big data using Spark and Hadoop."),
    ("Data Science", "Machine learning engineer specialising in NLP, transformers, BERT, sentiment analysis, scikit-learn, Keras and AWS Sagemaker deployment."),
    ("Web Designing", "Frontend developer with HTML, CSS, JavaScript, React, Vue, Tailwind, Bootstrap, responsive design, Figma and Adobe XD."),
    ("Web Designing", "UI/UX designer skilled in Figma, Sketch, prototyping, wireframing, HTML, CSS and accessibility design."),
    ("Web Designing", "Web designer experienced in WordPress, Elementor, HTML, CSS, JavaScript, SEO and cross-browser compatibility."),
    ("Java Developer", "Senior Java developer with Spring Boot, Hibernate, REST APIs, microservices, Kafka, MySQL, Docker, Kubernetes and AWS."),
    ("Java Developer", "Java backend engineer skilled in Spring, JPA, Maven, Jenkins, CI/CD, JUnit and PostgreSQL."),
    ("Java Developer", "Full-stack Java developer with Spring Boot, Angular, TypeScript, Docker and Azure deployment."),
    ("Python Developer", "Python developer with Django, Flask, FastAPI, REST APIs, PostgreSQL, Celery, Redis and Docker."),
    ("Python Developer", "Backend Python engineer skilled in FastAPI, async programming, pytest, GitHub Actions, AWS Lambda and DynamoDB."),
    ("Python Developer", "Python automation engineer experienced in Selenium, pytest, BeautifulSoup, Scrapy, pandas and Airflow."),
    ("DevOps Engineer", "DevOps engineer with AWS, Azure, GCP, Docker, Kubernetes, Terraform, Ansible, Jenkins, GitLab CI and Prometheus."),
    ("DevOps Engineer", "Cloud DevOps specialist skilled in Kubernetes, Helm, ArgoCD, Terraform, AWS EKS and observability with Grafana."),
    ("DevOps Engineer", "Site reliability engineer with Linux, Bash, Python, Docker, Kubernetes, monitoring and incident response."),
    ("HR", "HR manager with recruitment, talent acquisition, employee engagement, payroll, HRIS, Workday and labour law expertise."),
    ("HR", "Human resources business partner experienced in performance management, L&D, onboarding and DEI initiatives."),
    ("HR", "HR generalist skilled in recruiting, compensation, benefits administration and conflict resolution."),
    ("Sales", "Sales executive with B2B sales, CRM, Salesforce, lead generation, cold calling, negotiation and account management."),
    ("Sales", "Enterprise sales manager experienced in SaaS sales, pipeline management, HubSpot, forecasting and team leadership."),
    ("Sales", "Inside sales representative with strong communication, prospecting, demo presentations and quota attainment."),
    ("Mechanical Engineer", "Mechanical engineer skilled in AutoCAD, SolidWorks, ANSYS, CATIA, GD&T, FEA and product design."),
    ("Mechanical Engineer", "Design engineer with SolidWorks, Creo, manufacturing processes, CNC, tolerance analysis and prototyping."),
    ("Mechanical Engineer", "HVAC mechanical engineer experienced in thermodynamics, fluid mechanics, AutoCAD and Revit MEP."),
    ("Civil Engineer", "Civil engineer with AutoCAD, Revit, STAAD Pro, structural analysis, project management and construction supervision."),
    ("Civil Engineer", "Site engineer skilled in quantity surveying, BOQ, MS Project, Primavera and quality control."),
    ("Civil Engineer", "Structural engineer with ETABS, SAP2000, concrete and steel design, and seismic analysis."),
    ("Business Analyst", "Business analyst with requirements gathering, SQL, Tableau, Power BI, Jira, Agile, Scrum and stakeholder management."),
    ("Business Analyst", "BA experienced in process mapping, BPMN, user stories, UAT and data-driven decision making."),
    ("Business Analyst", "Product analyst skilled in SQL, Python, A/B testing, dashboards and KPI tracking."),
]


def load_dataset() -> pd.DataFrame:
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        df = df.rename(columns={c: c.strip() for c in df.columns})
        # Common Kaggle file has columns "Category", "Resume"
        if "Category" not in df.columns or "Resume" not in df.columns:
            raise ValueError(
                f"{DATA_PATH} must contain 'Category' and 'Resume' columns"
            )
        return df[["Category", "Resume"]].dropna()
    print(f"[i] {DATA_PATH} not found — using built-in sample dataset.")
    # Replicate samples to make a workable training set
    rows = SAMPLE_ROWS * 8
    return pd.DataFrame(rows, columns=["Category", "Resume"])


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train() -> dict:
    df = load_dataset()
    print(f"[i] Loaded {len(df)} resumes across {df['Category'].nunique()} categories.")

    df["clean"] = df["Resume"].astype(str).apply(clean_text)

    le = LabelEncoder()
    y = le.fit_transform(df["Category"])

    vec = TfidfVectorizer(
        sublinear_tf=True, ngram_range=(1, 2), max_features=20000, min_df=1
    )
    X = vec.fit_transform(df["clean"])

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if min(np.bincount(y)) > 1 else None
    )

    candidates = {
        "Linear SVM": LinearSVC(C=1.0),
        "Logistic Regression": LogisticRegression(max_iter=2000, n_jobs=None),
        "KNN": KNeighborsClassifier(n_neighbors=3),
    }

    comparison = {}
    best_name, best_model, best_acc = None, None, -1.0
    for name, model in candidates.items():
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        acc = accuracy_score(y_te, preds)
        comparison[name] = {
            "accuracy": round(acc, 4),
            "precision": round(precision_score(y_te, preds, average="weighted", zero_division=0), 4),
            "recall": round(recall_score(y_te, preds, average="weighted", zero_division=0), 4),
            "f1": round(f1_score(y_te, preds, average="weighted", zero_division=0), 4),
        }
        print(f"  - {name:<20s} acc={acc:.4f}")
        if acc > best_acc:
            best_acc, best_name, best_model = acc, name, model

    print(f"[✓] Best model: {best_name} (accuracy={best_acc:.4f})")

    preds = best_model.predict(X_te)
    report = classification_report(
        y_te, preds, target_names=le.classes_, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_te, preds).tolist()

    # Persist artifacts
    joblib.dump(best_model, MODELS_DIR / "classifier.pkl")
    joblib.dump(vec, MODELS_DIR / "tfidf_vectorizer.pkl")
    joblib.dump(le, MODELS_DIR / "label_encoder.pkl")

    metrics = {
        "best_model": best_name,
        "accuracy": round(best_acc, 4),
        "precision_weighted": comparison[best_name]["precision"],
        "recall_weighted": comparison[best_name]["recall"],
        "f1_weighted": comparison[best_name]["f1"],
        "classes": list(le.classes_),
        "classification_report": report,
        "confusion_matrix": cm,
        "comparison": comparison,
        "n_samples": int(len(df)),
        "n_classes": int(len(le.classes_)),
    }
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"[✓] Artifacts saved to {MODELS_DIR}")
    return metrics


if __name__ == "__main__":
    train()

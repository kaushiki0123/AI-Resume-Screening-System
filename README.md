# Intelligent Resume Screening System

An interactive NLP-powered resume screening tool that classifies resumes into job categories and ranks them against a job description using TF-IDF + cosine similarity. Built with Python, Scikit-learn, NLTK, and Streamlit.

## Features

- **Resume Category Classification** — predicts the job category of a resume (25+ categories) using a TF-IDF + Linear SVM / Logistic Regression / KNN model.
- **Job-Description Matching** — ranks one or many resumes against a pasted job description using cosine similarity over TF-IDF vectors.
- **Multi-file Upload** — supports `.pdf`, `.docx`, and `.txt`.
- **Skill Extraction** — pulls common tech/soft skills from the resume text.
- **Accuracy Dashboard** — interactive Streamlit page showing accuracy, precision, recall, F1, confusion matrix and per-class metrics on the held-out test set.
- **Train Your Own Model** — `src/train_model.py` retrains end-to-end from `data/UpdatedResumeDataSet.csv`.

## Project Structure

```
resume_screener/
├── app.py                       # Streamlit UI (entry point)
├── requirements.txt
├── README.md
├── data/
│   └── UpdatedResumeDataSet.csv # Training data (auto-generated sample if missing)
├── models/
│   ├── classifier.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── label_encoder.pkl
│   └── metrics.json
└── src/
    ├── __init__.py
    ├── preprocess.py            # Text cleaning + skill extraction
    ├── file_parser.py           # PDF / DOCX / TXT readers
    ├── train_model.py           # Train + evaluate + save artifacts
    └── matcher.py               # JD ↔ resume similarity scoring
```

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Place the Kaggle "Resume Dataset" at
#    data/UpdatedResumeDataSet.csv
#    Columns: Category,Resume
#    If missing, a small synthetic sample is generated automatically so the
#    pipeline still runs end-to-end.

# 3. Train the model (creates everything in models/)
python -m src.train_model

# 4. Launch the app
streamlit run app.py
```

## Dataset

Recommended: [Kaggle — Resume Dataset](https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset)
(`UpdatedResumeDataSet.csv`, 962 resumes across 25 categories).

Drop the CSV into `data/` and rerun training to get real-world accuracy
(~99% on this dataset with TF-IDF + Linear SVM).

## Accuracy Metrics

After training, open the **"Model Performance"** page in the sidebar to see:

- Overall accuracy / weighted precision / recall / F1
- Per-class classification report (sortable table)
- Confusion matrix heatmap
- Algorithm comparison (SVM vs Logistic Regression vs KNN vs Random Forest)

## Tech Stack

Python · scikit-learn · NLTK · pandas · NumPy · Streamlit · Plotly · PyPDF2 · python-docx

## License

MIT

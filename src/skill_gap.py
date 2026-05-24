SKILLS = [
    "python",
    "sql",
    "machine learning",
    "deep learning",
    "power bi",
    "excel",
    "tensorflow",
    "pandas",
    "numpy",
    "aws",
    "docker",
    "tableau",
    "communication",
    "data analysis",
    "java",
    "c++",
]

def find_missing_skills(resume_text, jd_text):

    resume_text = resume_text.lower()
    jd_text = jd_text.lower()

    resume_skills = []
    jd_skills = []

    for skill in SKILLS:

        if skill in resume_text:
            resume_skills.append(skill)

        if skill in jd_text:
            jd_skills.append(skill)

    missing = list(
        set(jd_skills) - set(resume_skills)
    )

    return missing
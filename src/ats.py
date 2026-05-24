COMMON_SKILLS = [
    "python",
    "sql",
    "machine learning",
    "deep learning",
    "java",
    "power bi",
    "excel",
    "communication",
    "tensorflow",
    "pandas",
    "numpy",
    "aws",
    "docker",
    "tableau",
]

def calculate_ats_score(resume_text):

    score = 0

    text = resume_text.lower()

    matched_skills = []

    for skill in COMMON_SKILLS:

        if skill in text:

            score += 6
            matched_skills.append(skill)

    # resume length
    word_count = len(text.split())

    if word_count > 400:
        score += 10

    # sections
    important_sections = [
        "skills",
        "projects",
        "education",
        "experience",
    ]

    for section in important_sections:

        if section in text:
            score += 5

    score = min(score, 100)

    return score, matched_skills
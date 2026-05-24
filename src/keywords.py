from collections import Counter
import re

STOPWORDS = {
    "the", "and", "is", "in", "to",
    "of", "for", "a", "on", "with",
    "as", "an", "by", "at"
}

def extract_keywords(text, top_n=15):

    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())

    filtered = [
        word for word in words
        if word not in STOPWORDS and len(word) > 2
    ]

    counts = Counter(filtered)

    keywords = counts.most_common(top_n)

    return keywords
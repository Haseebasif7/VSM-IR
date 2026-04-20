import os
import re
from nltk.stem import PorterStemmer

_BASE = os.path.dirname(os.path.abspath(__file__))
stop_words = set(open(os.path.join(_BASE, "stopwords.txt")).read().split())
stemmer = PorterStemmer()

def preprocess(text):
    text = text.lower()
    tokens = re.findall(r"\b\w+\b", text)
    processed = []
    for token in tokens:
        if token not in stop_words:
            processed.append(stemmer.stem(token))
    return processed

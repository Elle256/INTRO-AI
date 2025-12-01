import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import sent_tokenize
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import re

# Download tokenizer
nltk.download('punkt')

# Load data
df = pd.read_csv(r"C:\Users\Lenovo\OneDrive\文档\tennis_articles.csv", encoding="unicode_escape")

texts = df["article"].fillna("")

# Split into sentences
sentences = []
for text in texts:
    sentences.extend(sent_tokenize(text))

# Clean sentences
def clean_text(s):
    return re.sub(r'[^a-zA-Z0-9À-Ỵà-ỹ]', ' ', s).lower()

clean_sentences = [clean_text(s) for s in sentences]

# Remove empty sentences
filtered = [(s, c) for s, c in zip(sentences, clean_sentences) if c.strip() != ""]
sentences, clean_sentences = zip(*filtered)

# TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer()
sentence_vectors = vectorizer.fit_transform(clean_sentences).toarray()

# Similarity matrix
sim_mat = cosine_similarity(sentence_vectors)

# Remove diagonal 1.0
np.fill_diagonal(sim_mat, 0)

# PageRank
nx_graph = nx.from_numpy_array(sim_mat)
scores = nx.pagerank(nx_graph)

# Ranking
ranked = sorted(((scores[i], s) for i, s in enumerate(sentences)), reverse=True)

# Output summary
print("=== SUMMARY ===")
for i in range(3):
    print("-", ranked[i][1])

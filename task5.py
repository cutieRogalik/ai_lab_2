import pandas as pd
from nltk.corpus import brown
from sklearn.feature_extraction.text import CountVectorizer

N = 1000
M = 20

words = brown.words()[:N]
chunks = []

for i in range(0, len(words), M):
    chunk = words[i:i + M]
    chunks.append(" ".join(chunk))

documents = {}

for index, chunk in enumerate(chunks):
    documents[index] = chunk

vectorizer = CountVectorizer()
matrix = vectorizer.fit_transform(documents.values())
feature_names = vectorizer.get_feature_names_out()

df = pd.DataFrame(
    matrix.toarray(),
    columns=feature_names,
    index=documents.keys()
)
print("Количество документов:", len(documents))
print(matrix.toarray())
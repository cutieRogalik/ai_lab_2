from nltk.corpus import brown

N = 1000
M = 20

words = brown.words()[:N]

chunks = []

for i in range(0, len(words), M):
    chunk = words[i:i + M]
    chunks.append(chunk)

for i, chunk in enumerate(chunks[:20]):
    chunk_text = " ".join(chunk)
    print(f"Чанк {i + 1}: {chunk_text[:50]}")

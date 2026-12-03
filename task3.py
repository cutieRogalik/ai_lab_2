from nltk.stem import WordNetLemmatizer

words = [
    "book",
    "booking",
    "sell",
    "seller",
    "selling",
    "connected",
    "connecting",
    "connection",
    "some",
    "something",
    "someone",
    "somebody"
]

lemmatizer = WordNetLemmatizer()

print(f"{'Слово':<15} {'Существительное':<20} {'Глагол':<15}")
print("-" * 50)

for word in words:
    noun = lemmatizer.lemmatize(word, pos='n')
    verb = lemmatizer.lemmatize(word, pos='v')

    print(f"{word:<15} {noun:<20} {verb:<15}")

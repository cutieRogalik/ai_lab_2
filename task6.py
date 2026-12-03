from sklearn.datasets import fetch_20newsgroups
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.feature_extraction.text import CountVectorizer

categories = [
    'talk.politics.guns',
    'sci.space',
    'comp.windows.x',
    'comp.graphics',
    'rec.autos'
]

training_data = fetch_20newsgroups(
    subset='train',
    categories=categories,
    shuffle=True,
    random_state=42,
    remove=('headers', 'footers', 'quotes')
)

print("Количество документов:", len(training_data.data))
print("Категории:", training_data.target_names)

count_vectorizer = CountVectorizer()

train_counts = count_vectorizer.fit_transform(training_data.data)

tfidf_transformer = TfidfTransformer()

train_tfidf = tfidf_transformer.fit_transform(train_counts)

test_data = [
    "People want stricter laws about guns.",
    "NASA plans to send a new rocket into space.",
    "I use X Window System on my Linux computer.",
    "I like making 3D models and editing pictures.",
    "My father bought a new car with a powerful engine."
]

classifier = MultinomialNB().fit(
    train_tfidf,
    training_data.target
)

test_counts = count_vectorizer.transform(test_data)

input_tfidf = tfidf_transformer.transform(test_counts)

predictions = classifier.predict(input_tfidf)

print("\nРезультаты классификации:\n")

for text, prediction in zip(test_data, predictions):
    category = training_data.target_names[prediction]

    print("Предложение:", text)
    print("Предсказанная категория:", category)
    print("-" * 60)
